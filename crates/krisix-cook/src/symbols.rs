//! Debug symbol table mapping numeric brain identifiers to authored names (`SectionKind::DEBUG_SYMBOLS`).

#[cfg(feature = "alloc")]
use alloc::{collections::BTreeMap, format, string::String, vec::Vec};

#[cfg(feature = "alloc")]
use krisix::{
    identity::{ActionId, InputKey, PoolId, ScopeId},
    intent::{IntentEvent, IntentSlot},
    wire::WireError,
    world::TraceEvent,
};

#[cfg(feature = "alloc")]
use crate::CookError;

/// Frozen schema version for optional `SectionKind::DEBUG_SYMBOLS`.
pub const DEBUG_SYMBOLS_SCHEMA_VERSION: u16 = 1;

/// Human-readable symbol table emitted offline by `krisix-cook` for trace hydration.
///
/// Never participates in simulation state or canonical digests.
#[cfg(feature = "alloc")]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DebugSymbolTable {
    /// Scope names keyed by `ScopeId`.
    pub scopes: BTreeMap<ScopeId, String>,
    /// Action names keyed by `ActionId`.
    pub actions: BTreeMap<ActionId, String>,
    /// Quota pool names keyed by `PoolId`.
    pub quota_pools: BTreeMap<PoolId, String>,
    /// Transient slot names keyed by slot index.
    pub transient_slots: BTreeMap<u16, String>,
    /// Persistent slot names keyed by slot index.
    pub persistent_slots: BTreeMap<u16, String>,
    /// Optional input axis names keyed by `InputKey`.
    pub inputs: BTreeMap<InputKey, String>,
}

/// Human-readable offline trace summary hydrated from a [TraceEvent] and [DebugSymbolTable].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HydratedTrace {
    /// Simulation tick.
    pub tick: u64,
    /// Agent identifier.
    pub agent_id: u64,
    /// Stage label.
    pub stage: &'static str,
    /// Optional scope name when supplied by the caller.
    pub scope_name: Option<String>,
    /// Optional action name when supplied by the caller.
    pub action_name: Option<String>,
    /// Concise formatted log line.
    pub summary: String,
}

#[cfg(feature = "alloc")]
impl DebugSymbolTable {
    /// Look up a scope name by identifier.
    pub fn scope_name(&self, id: ScopeId) -> Option<&str> {
        self.scopes.get(&id).map(String::as_str)
    }

    /// Look up an action name by identifier.
    pub fn action_name(&self, id: ActionId) -> Option<&str> {
        self.actions.get(&id).map(String::as_str)
    }

    /// Look up a quota pool name by identifier.
    pub fn pool_name(&self, id: PoolId) -> Option<&str> {
        self.quota_pools.get(&id).map(String::as_str)
    }

    /// Look up a transient slot name by index.
    pub fn transient_slot_name(&self, index: u16) -> Option<&str> {
        self.transient_slots.get(&index).map(String::as_str)
    }

    /// Look up a persistent slot name by index.
    pub fn persistent_slot_name(&self, index: u16) -> Option<&str> {
        self.persistent_slots.get(&index).map(String::as_str)
    }

    /// Look up an input axis name by identifier.
    pub fn input_name(&self, key: InputKey) -> Option<&str> {
        self.inputs.get(&key).map(String::as_str)
    }

    /// Format a committed [IntentSlot] into a human-readable diagnostic summary.
    pub fn hydrate_intent_slot(&self, slot: IntentSlot) -> String {
        let act = self.action_name(slot.action).unwrap_or("unknown_action");
        format!(
            "agent={} ch={} exec={} action={}({:?}) target={:?}",
            slot.key.agent.0,
            slot.key.channel.0,
            slot.key.execution.0,
            act,
            slot.action.0,
            slot.target
        )
    }

    /// Format a committed [IntentEvent] into a human-readable diagnostic summary.
    pub fn hydrate_intent_event(&self, event: IntentEvent) -> String {
        match event {
            IntentEvent::Enter(slot, delivery) => {
                format!(
                    "Enter {} delivery={delivery:?}",
                    self.hydrate_intent_slot(slot)
                )
            }
            IntentEvent::Exit(key, reason) => {
                format!(
                    "Exit agent={} ch={} exec={} reason={reason:?}",
                    key.agent.0, key.channel.0, key.execution.0
                )
            }
        }
    }

    /// Hydrate a runtime [TraceEvent] with optional authored scope and action names.
    pub fn hydrate_trace(
        &self,
        event: TraceEvent,
        scope: Option<ScopeId>,
        action: Option<ActionId>,
    ) -> HydratedTrace {
        let stage = match event.stage_id {
            krisix::snapshot::StageId::FreezeValidate => "FreezeValidate",
            krisix::snapshot::StageId::MandatoryInvalidations => "MandatoryInvalidations",
            krisix::snapshot::StageId::ReadOnlyProposals => "ReadOnlyProposals",
            krisix::snapshot::StageId::ChannelAndResourceArbitration => {
                "ChannelAndResourceArbitration"
            }
            krisix::snapshot::StageId::GlobalQuotaArbitration => "GlobalQuotaArbitration",
            krisix::snapshot::StageId::AtomicCommit => "AtomicCommit",
            krisix::snapshot::StageId::IntentPublication => "IntentPublication",
        };
        let scope_name = scope.and_then(|s| self.scope_name(s)).map(String::from);
        let action_name = action.and_then(|a| self.action_name(a)).map(String::from);
        let scope_disp = match (&scope_name, scope) {
            (Some(name), _) => name.clone(),
            (None, Some(s)) => format!("#{}", s.0),
            (None, None) => String::from("-"),
        };
        let action_disp = match (&action_name, action) {
            (Some(name), _) => name.clone(),
            (None, Some(a)) => format!("#{}", a.0),
            (None, None) => String::from("-"),
        };
        let summary = format!(
            "tick={} agent={} stage={} scope={} action={}",
            event.tick.0, event.agent.0, stage, scope_disp, action_disp,
        );
        HydratedTrace {
            tick: event.tick.0,
            agent_id: event.agent.0,
            stage,
            scope_name,
            action_name,
            summary,
        }
    }

    /// Encode into the optional `SectionKind::DEBUG_SYMBOLS` v1 payload format.
    pub fn encode_payload(&self) -> Result<Vec<u8>, CookError> {
        let mut out = Vec::new();
        write_u16_map(&mut out, self.scopes.iter().map(|(k, v)| (k.0, v.as_str())))?;
        write_u16_map(
            &mut out,
            self.actions.iter().map(|(k, v)| (k.0, v.as_str())),
        )?;
        write_u16_map(
            &mut out,
            self.quota_pools.iter().map(|(k, v)| (k.0, v.as_str())),
        )?;
        write_u16_map(
            &mut out,
            self.transient_slots.iter().map(|(k, v)| (*k, v.as_str())),
        )?;
        write_u16_map(
            &mut out,
            self.persistent_slots.iter().map(|(k, v)| (*k, v.as_str())),
        )?;
        write_u16_map(&mut out, self.inputs.iter().map(|(k, v)| (k.0, v.as_str())))?;
        Ok(out)
    }

    /// Decode from an optional `SectionKind::DEBUG_SYMBOLS` v1 payload.
    pub fn decode_payload(payload: &[u8]) -> Result<Self, CookError> {
        let mut pos = 0usize;
        let scopes = read_u16_map(payload, &mut pos)?
            .into_iter()
            .map(|(k, v)| (ScopeId(k), v))
            .collect();
        let actions = read_u16_map(payload, &mut pos)?
            .into_iter()
            .map(|(k, v)| (ActionId(k), v))
            .collect();
        let quota_pools = read_u16_map(payload, &mut pos)?
            .into_iter()
            .map(|(k, v)| (PoolId(k), v))
            .collect();
        let transient_slots = read_u16_map(payload, &mut pos)?;
        let persistent_slots = read_u16_map(payload, &mut pos)?;
        let inputs = read_u16_map(payload, &mut pos)?
            .into_iter()
            .map(|(k, v)| (InputKey(k), v))
            .collect();
        if pos != payload.len() {
            return Err(CookError::Wire(WireError::OutOfBounds));
        }
        Ok(Self {
            scopes,
            actions,
            quota_pools,
            transient_slots,
            persistent_slots,
            inputs,
        })
    }
}

#[cfg(feature = "alloc")]
fn write_u16_map<'a>(
    out: &mut Vec<u8>,
    entries: impl ExactSizeIterator<Item = (u16, &'a str)>,
) -> Result<(), CookError> {
    let count = u32::try_from(entries.len()).map_err(|_| CookError::CapacityExceeded)?;
    out.extend_from_slice(&count.to_le_bytes());
    for (k, name) in entries {
        out.extend_from_slice(&k.to_le_bytes());
        let len = u32::try_from(name.len()).map_err(|_| CookError::CapacityExceeded)?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    Ok(())
}

#[cfg(feature = "alloc")]
fn read_u16_map(src: &[u8], pos: &mut usize) -> Result<BTreeMap<u16, String>, CookError> {
    let end_c = pos
        .checked_add(4)
        .ok_or(CookError::Wire(WireError::Overflow))?;
    let c_bytes = src
        .get(*pos..end_c)
        .ok_or(CookError::Wire(WireError::OutOfBounds))?;
    let count = usize::try_from(u32::from_le_bytes([
        c_bytes[0], c_bytes[1], c_bytes[2], c_bytes[3],
    ]))
    .map_err(|_| CookError::Wire(WireError::Overflow))?;
    *pos = end_c;
    if count > 65_536 || count.saturating_mul(6) > src.len().saturating_sub(*pos) {
        return Err(CookError::Wire(WireError::OutOfBounds));
    }
    let mut map = BTreeMap::new();
    let mut prev_key: Option<u16> = None;
    for _ in 0..count {
        let end_h = pos
            .checked_add(6)
            .ok_or(CookError::Wire(WireError::Overflow))?;
        let h = src
            .get(*pos..end_h)
            .ok_or(CookError::Wire(WireError::OutOfBounds))?;
        let key = u16::from_le_bytes([h[0], h[1]]);
        if let Some(prev) = prev_key {
            if key == prev {
                return Err(CookError::Wire(WireError::DuplicateKind));
            }
            if key < prev {
                return Err(CookError::Wire(WireError::Unsorted));
            }
        }
        prev_key = Some(key);
        let len = usize::try_from(u32::from_le_bytes([h[2], h[3], h[4], h[5]]))
            .map_err(|_| CookError::Wire(WireError::Overflow))?;
        *pos = end_h;
        let end_s = pos
            .checked_add(len)
            .ok_or(CookError::Wire(WireError::Overflow))?;
        let raw = src
            .get(*pos..end_s)
            .ok_or(CookError::Wire(WireError::OutOfBounds))?;
        *pos = end_s;
        let text =
            core::str::from_utf8(raw).map_err(|_| CookError::Wire(WireError::InvalidFlags))?;
        if map.insert(key, String::from(text)).is_some() {
            return Err(CookError::Wire(WireError::DuplicateKind));
        }
    }
    Ok(map)
}

#[cfg(feature = "serde")]
impl serde::Serialize for DebugSymbolTable {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let scopes: BTreeMap<u16, &str> =
            self.scopes.iter().map(|(k, v)| (k.0, v.as_str())).collect();
        let actions: BTreeMap<u16, &str> = self
            .actions
            .iter()
            .map(|(k, v)| (k.0, v.as_str()))
            .collect();
        let quota_pools: BTreeMap<u16, &str> = self
            .quota_pools
            .iter()
            .map(|(k, v)| (k.0, v.as_str()))
            .collect();
        let inputs: BTreeMap<u16, &str> =
            self.inputs.iter().map(|(k, v)| (k.0, v.as_str())).collect();
        let mut st = serializer.serialize_struct("DebugSymbolTable", 6)?;
        st.serialize_field("scopes", &scopes)?;
        st.serialize_field("actions", &actions)?;
        st.serialize_field("quota_pools", &quota_pools)?;
        st.serialize_field("transient_slots", &self.transient_slots)?;
        st.serialize_field("persistent_slots", &self.persistent_slots)?;
        st.serialize_field("inputs", &inputs)?;
        st.end()
    }
}

#[cfg(feature = "serde")]
struct UniqueU16Map(BTreeMap<u16, String>);

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for UniqueU16Map {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct UniqueMapVisitor;
        impl<'de> serde::de::Visitor<'de> for UniqueMapVisitor {
            type Value = UniqueU16Map;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a map of unique u16 IDs to symbol names")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((k, v)) = map.next_entry::<u16, String>()? {
                    if out.insert(k, v).is_some() {
                        return Err(serde::de::Error::custom(format!("duplicate symbol ID {k}")));
                    }
                }
                Ok(UniqueU16Map(out))
            }
        }
        deserializer.deserialize_map(UniqueMapVisitor)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for DebugSymbolTable {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TableVisitor;
        impl<'de> serde::de::Visitor<'de> for TableVisitor {
            type Value = DebugSymbolTable;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a map or 6-field sequence representing DebugSymbolTable")
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let scopes: UniqueU16Map = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let actions: UniqueU16Map = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let quota_pools: UniqueU16Map = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let transient_slots: UniqueU16Map = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                let persistent_slots: UniqueU16Map = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                let inputs: UniqueU16Map = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(5, &self))?;
                Ok(DebugSymbolTable {
                    scopes: scopes.0.into_iter().map(|(k, v)| (ScopeId(k), v)).collect(),
                    actions: actions
                        .0
                        .into_iter()
                        .map(|(k, v)| (ActionId(k), v))
                        .collect(),
                    quota_pools: quota_pools
                        .0
                        .into_iter()
                        .map(|(k, v)| (PoolId(k), v))
                        .collect(),
                    transient_slots: transient_slots.0,
                    persistent_slots: persistent_slots.0,
                    inputs: inputs
                        .0
                        .into_iter()
                        .map(|(k, v)| (InputKey(k), v))
                        .collect(),
                })
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut scopes: Option<BTreeMap<ScopeId, String>> = None;
                let mut actions: Option<BTreeMap<ActionId, String>> = None;
                let mut quota_pools: Option<BTreeMap<PoolId, String>> = None;
                let mut transient_slots: Option<BTreeMap<u16, String>> = None;
                let mut persistent_slots: Option<BTreeMap<u16, String>> = None;
                let mut inputs: Option<BTreeMap<InputKey, String>> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "scopes" => {
                            if scopes.is_some() {
                                return Err(serde::de::Error::duplicate_field("scopes"));
                            }
                            let raw: UniqueU16Map = map.next_value()?;
                            scopes =
                                Some(raw.0.into_iter().map(|(k, v)| (ScopeId(k), v)).collect());
                        }
                        "actions" => {
                            if actions.is_some() {
                                return Err(serde::de::Error::duplicate_field("actions"));
                            }
                            let raw: UniqueU16Map = map.next_value()?;
                            actions =
                                Some(raw.0.into_iter().map(|(k, v)| (ActionId(k), v)).collect());
                        }
                        "quota_pools" => {
                            if quota_pools.is_some() {
                                return Err(serde::de::Error::duplicate_field("quota_pools"));
                            }
                            let raw: UniqueU16Map = map.next_value()?;
                            quota_pools =
                                Some(raw.0.into_iter().map(|(k, v)| (PoolId(k), v)).collect());
                        }
                        "transient_slots" => {
                            if transient_slots.is_some() {
                                return Err(serde::de::Error::duplicate_field("transient_slots"));
                            }
                            let raw: UniqueU16Map = map.next_value()?;
                            transient_slots = Some(raw.0);
                        }
                        "persistent_slots" => {
                            if persistent_slots.is_some() {
                                return Err(serde::de::Error::duplicate_field("persistent_slots"));
                            }
                            let raw: UniqueU16Map = map.next_value()?;
                            persistent_slots = Some(raw.0);
                        }
                        "inputs" => {
                            if inputs.is_some() {
                                return Err(serde::de::Error::duplicate_field("inputs"));
                            }
                            let raw: UniqueU16Map = map.next_value()?;
                            inputs =
                                Some(raw.0.into_iter().map(|(k, v)| (InputKey(k), v)).collect());
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(DebugSymbolTable {
                    scopes: scopes.unwrap_or_default(),
                    actions: actions.unwrap_or_default(),
                    quota_pools: quota_pools.unwrap_or_default(),
                    transient_slots: transient_slots.unwrap_or_default(),
                    persistent_slots: persistent_slots.unwrap_or_default(),
                    inputs: inputs.unwrap_or_default(),
                })
            }
        }
        deserializer.deserialize_struct(
            "DebugSymbolTable",
            &[
                "scopes",
                "actions",
                "quota_pools",
                "transient_slots",
                "persistent_slots",
                "inputs",
            ],
            TableVisitor,
        )
    }
}

#[cfg(feature = "serde")]
impl serde::Serialize for HydratedTrace {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = serializer.serialize_struct("HydratedTrace", 6)?;
        st.serialize_field("tick", &self.tick)?;
        st.serialize_field("agent_id", &self.agent_id)?;
        st.serialize_field("stage", &self.stage)?;
        st.serialize_field("scope_name", &self.scope_name)?;
        st.serialize_field("action_name", &self.action_name)?;
        st.serialize_field("summary", &self.summary)?;
        st.end()
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use super::*;
    use alloc::{boxed::Box, vec, vec::Vec};
    use serde::de::{
        self, Deserializer, IntoDeserializer, MapAccess, SeqAccess, Visitor,
        value::{Error as DeError, StrDeserializer, U16Deserializer},
    };

    #[derive(Clone)]
    enum Node {
        Pairs(Vec<(u16, &'static str)>),
        Seq(Vec<Node>),
        Map(Vec<(&'static str, Node)>),
    }

    struct NodeDe(Node);

    impl<'de> Deserializer<'de> for NodeDe {
        type Error = DeError;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            match self.0 {
                Node::Pairs(pairs) => visitor.visit_map(PairMap(pairs.into_iter(), None)),
                Node::Seq(items) => visitor.visit_seq(NodeSeq(items.into_iter())),
                Node::Map(fields) => visitor.visit_map(FieldMap(fields.into_iter(), None)),
            }
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    struct PairMap(
        alloc::vec::IntoIter<(u16, &'static str)>,
        Option<&'static str>,
    );
    impl<'de> MapAccess<'de> for PairMap {
        type Error = DeError;

        fn next_key_seed<K: de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            match self.0.next() {
                Some((k, v)) => {
                    self.1 = Some(v);
                    seed.deserialize(U16Deserializer::<DeError>::new(k))
                        .map(Some)
                }
                None => Ok(None),
            }
        }

        fn next_value_seed<V: de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            let v = self.1.take().expect("value paired with key");
            seed.deserialize(StrDeserializer::<DeError>::new(v))
        }
    }

    struct NodeSeq(alloc::vec::IntoIter<Node>);
    impl<'de> SeqAccess<'de> for NodeSeq {
        type Error = DeError;

        fn next_element_seed<T: de::DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            match self.0.next() {
                Some(n) => seed.deserialize(NodeDe(n)).map(Some),
                None => Ok(None),
            }
        }
    }

    struct FieldMap(alloc::vec::IntoIter<(&'static str, Node)>, Option<Node>);
    impl<'de> MapAccess<'de> for FieldMap {
        type Error = DeError;

        fn next_key_seed<K: de::DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            match self.0.next() {
                Some((k, v)) => {
                    self.1 = Some(v);
                    seed.deserialize(k.into_deserializer()).map(Some)
                }
                None => Ok(None),
            }
        }

        fn next_value_seed<V: de::DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            let v = self.1.take().expect("value paired with key");
            seed.deserialize(NodeDe(v))
        }
    }

    #[test]
    fn debug_symbol_table_deserializes_from_both_map_and_sequence() {
        let fields = [
            ("scopes", Node::Pairs(vec![(1, "root")])),
            ("actions", Node::Pairs(vec![(2, "hide")])),
            ("quota_pools", Node::Pairs(vec![(3, "cover")])),
            ("transient_slots", Node::Pairs(vec![(4, "flag")])),
            ("persistent_slots", Node::Pairs(vec![(5, "kills")])),
            ("inputs", Node::Pairs(vec![(6, "hp")])),
        ];
        let from_map = <DebugSymbolTable as serde::Deserialize>::deserialize(NodeDe(Node::Map(
            fields.to_vec(),
        )))
        .unwrap();
        let seq_nodes: Vec<Node> = fields.iter().map(|(_, n)| n.clone()).collect();
        let from_seq = <DebugSymbolTable as serde::Deserialize>::deserialize(NodeDe(Node::Seq(
            seq_nodes.clone(),
        )))
        .unwrap();
        assert_eq!(from_map, from_seq);
        assert_eq!(from_map.scope_name(ScopeId(1)), Some("root"));
        assert_eq!(from_map.action_name(ActionId(2)), Some("hide"));
        assert_eq!(from_map.input_name(InputKey(6)), Some("hp"));

        // Truncated 5-element sequence must fail cleanly.
        let short = Box::new(Node::Seq(seq_nodes[..5].to_vec()));
        assert!(<DebugSymbolTable as serde::Deserialize>::deserialize(NodeDe(*short)).is_err());
    }

    #[test]
    fn debug_symbol_table_rejects_duplicate_fields_and_duplicate_ids() {
        for field in [
            "scopes",
            "actions",
            "quota_pools",
            "transient_slots",
            "persistent_slots",
            "inputs",
        ] {
            let dup_field = Node::Map(vec![
                (field, Node::Pairs(vec![])),
                (field, Node::Pairs(vec![])),
            ]);
            assert!(
                <DebugSymbolTable as serde::Deserialize>::deserialize(NodeDe(dup_field)).is_err(),
                "duplicate field {field} must be rejected"
            );

            let dup_id = Node::Map(vec![(field, Node::Pairs(vec![(7, "a"), (7, "b")]))]);
            assert!(
                <DebugSymbolTable as serde::Deserialize>::deserialize(NodeDe(dup_id)).is_err(),
                "duplicate symbol ID in {field} must be rejected"
            );
        }

        let dup_seq = Node::Seq(vec![
            Node::Pairs(vec![]),
            Node::Pairs(vec![(7, "a"), (7, "b")]),
            Node::Pairs(vec![]),
            Node::Pairs(vec![]),
            Node::Pairs(vec![]),
            Node::Pairs(vec![]),
        ]);
        assert!(<DebugSymbolTable as serde::Deserialize>::deserialize(NodeDe(dup_seq)).is_err());
    }
}
