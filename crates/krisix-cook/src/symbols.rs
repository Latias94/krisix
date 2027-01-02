//! Debug symbol table mapping numeric brain identifiers to authored names (`SectionKind::DEBUG_SYMBOLS`).

#[cfg(feature = "alloc")]
use alloc::{collections::BTreeMap, format, string::String, vec::Vec};

#[cfg(feature = "alloc")]
use krisix::{
    identity::{ActionId, CooldownGroupId, InputKey, PoolId, ScopeId},
    intent::{IntentEvent, IntentSlot},
    wire::{WireError, WireReader},
    world::TraceEvent,
};

#[cfg(feature = "alloc")]
use crate::CookError;

/// Frozen schema version for optional `SectionKind::DEBUG_SYMBOLS`.
pub const SYMBOLS_SCHEMA_VERSION: u16 = 1;
pub use SYMBOLS_SCHEMA_VERSION as DEBUG_SYMBOLS_SCHEMA_VERSION;

/// Human-readable symbol table emitted offline by `krisix-cook` for trace hydration.
///
/// Never participates in simulation state or canonical digests.
#[cfg(feature = "alloc")]
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DebugSymbolTable {
    /// Scope names keyed by `ScopeId`.
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    pub scopes: BTreeMap<ScopeId, String>,
    /// Action names keyed by `ActionId`.
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    pub actions: BTreeMap<ActionId, String>,
    /// Quota pool names keyed by `PoolId`.
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    pub quota_pools: BTreeMap<PoolId, String>,
    /// Transient slot names keyed by slot index.
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    pub transient_slots: BTreeMap<u16, String>,
    /// Persistent slot names keyed by slot index.
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    pub persistent_slots: BTreeMap<u16, String>,
    /// Host-managed slot names.
    #[cfg_attr(feature = "serde", serde(default, with = "symbol_map"))]
    pub group_slots: BTreeMap<u16, String>,
    /// Shared cooldown domains.
    #[cfg_attr(feature = "serde", serde(default, with = "symbol_map"))]
    pub cooldown_groups: BTreeMap<CooldownGroupId, String>,
    /// Optional input axis names keyed by `InputKey`.
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    pub inputs: BTreeMap<InputKey, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// Channel IDs.
    pub channels: BTreeMap<u8, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// Zero-based resource bits.
    pub resource_bits: BTreeMap<u8, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// Host event codes.
    pub events: BTreeMap<u32, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// Spatial probe kinds.
    pub probes: BTreeMap<u16, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// HTN fact keys.
    pub htn_facts: BTreeMap<u16, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// HTN task IDs.
    pub htn_tasks: BTreeMap<u16, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// Crowd archetype IDs.
    pub crowd_archetypes: BTreeMap<u16, String>,
    #[cfg_attr(feature = "serde", serde(with = "symbol_map"))]
    /// Crowd action IDs.
    pub crowd_actions: BTreeMap<u16, String>,
}

/// Human-readable offline trace summary hydrated from a [TraceEvent] and [DebugSymbolTable].
#[cfg(feature = "alloc")]
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct HydratedTrace {
    /// Simulation tick.
    pub tick: u64,
    /// Agent identifier.
    pub agent_id: u64,
    /// Stage label.
    pub stage: &'static str,
    /// Destination of a scope transition.
    pub scope_name: Option<String>,
    /// Action named in the event.
    pub action_name: Option<String>,
    /// Previous scope of a transition.
    pub from_scope_name: Option<String>,
    /// Channel of a proposal or execution.
    pub channel_name: Option<String>,
    /// Quota pool of a lease decision.
    pub pool_name: Option<String>,
    /// Conflicting resources in bit order.
    pub resource_names: Vec<String>,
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

    /// Resolve the identifiers carried by the runtime event itself.
    pub fn hydrate_trace(&self, event: TraceEvent) -> HydratedTrace {
        use krisix::world::TraceDetail::*;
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
        let mut trace = HydratedTrace {
            tick: event.tick.0,
            agent_id: event.agent.0,
            stage,
            scope_name: None,
            from_scope_name: None,
            action_name: None,
            channel_name: None,
            pool_name: None,
            resource_names: Vec::new(),
            summary: format!(
                "tick={} agent={} stage={} {:?}",
                event.tick.0, event.agent.0, stage, event.detail
            ),
        };
        match event.detail {
            MandatoryScheduled | AtomicCommit => {}
            ScopeTransition { from, to } => {
                trace.from_scope_name = self.scopes.get(&from).cloned();
                trace.scope_name = self.scopes.get(&to).cloned();
            }
            StaleFeedback { channel, .. } => {
                trace.channel_name = self.channels.get(&channel.0).cloned()
            }
            MandatoryExit {
                action, channel, ..
            }
            | ProposalWon {
                action, channel, ..
            }
            | LocalWinner {
                action, channel, ..
            }
            | LocalBlocked {
                action, channel, ..
            }
            | QuotaGranted {
                action, channel, ..
            }
            | QuotaRenewed {
                action, channel, ..
            }
            | QuotaDenied {
                action, channel, ..
            } => {
                trace.action_name = self.actions.get(&action).cloned();
                trace.channel_name = self.channels.get(&channel.0).cloned();
                match event.detail {
                    LocalBlocked { conflict_mask, .. } => {
                        trace.resource_names =
                            self.resources(conflict_mask.0).map(String::from).collect()
                    }
                    QuotaGranted { pool, .. }
                    | QuotaRenewed { pool, .. }
                    | QuotaDenied { pool, .. } => {
                        trace.pool_name = self.quota_pools.get(&pool).cloned()
                    }
                    _ => {}
                }
            }
        }
        use core::fmt::Write;
        for (key, name) in [
            ("from", &trace.from_scope_name),
            ("scope", &trace.scope_name),
            ("action", &trace.action_name),
            ("channel", &trace.channel_name),
            ("pool", &trace.pool_name),
        ] {
            if let Some(name) = name {
                let _ = write!(trace.summary, " {key}={name:?}");
            }
        }
        if !trace.resource_names.is_empty() {
            let _ = write!(trace.summary, " resources={:?}", trace.resource_names);
        }
        trace
    }
    pub(crate) fn resources(&self, mask: u32) -> impl Iterator<Item = &str> {
        self.resource_bits
            .range(..32)
            .filter_map(move |(&bit, name)| (mask & (1 << bit) != 0).then_some(name.as_str()))
    }

    /// Resolve a group slot label.
    pub fn group_slot_name(&self, i: u16) -> Option<&str> {
        self.group_slots.get(&i).map(String::as_str)
    }
    /// Resolve a cooldown group label.
    pub fn cooldown_group_name(&self, id: CooldownGroupId) -> Option<&str> {
        self.cooldown_groups.get(&id).map(String::as_str)
    }
    /// Encode the sixteen maps in schema order with native-width little-endian IDs.
    pub fn encode_payload(&self) -> Result<Vec<u8>, CookError> {
        let mut out = Vec::new();
        write_map(&mut out, &self.scopes)?;
        write_map(&mut out, &self.actions)?;
        write_map(&mut out, &self.quota_pools)?;
        write_map(&mut out, &self.transient_slots)?;
        write_map(&mut out, &self.persistent_slots)?;
        write_map(&mut out, &self.group_slots)?;
        write_map(&mut out, &self.cooldown_groups)?;
        write_map(&mut out, &self.inputs)?;
        write_map(&mut out, &self.channels)?;
        write_map(&mut out, &self.resource_bits)?;
        write_map(&mut out, &self.events)?;
        write_map(&mut out, &self.probes)?;
        write_map(&mut out, &self.htn_facts)?;
        write_map(&mut out, &self.htn_tasks)?;
        write_map(&mut out, &self.crowd_archetypes)?;
        write_map(&mut out, &self.crowd_actions)?;
        Ok(out)
    }
    /// Read a canonical v1 payload and reject trailing data.
    pub fn decode_payload(payload: &[u8]) -> Result<Self, CookError> {
        let mut reader = WireReader::new(payload);
        let table = Self {
            scopes: read_map(&mut reader)?,
            actions: read_map(&mut reader)?,
            quota_pools: read_map(&mut reader)?,
            transient_slots: read_map(&mut reader)?,
            persistent_slots: read_map(&mut reader)?,
            group_slots: read_map(&mut reader)?,
            cooldown_groups: read_map(&mut reader)?,
            inputs: read_map(&mut reader)?,
            channels: read_map(&mut reader)?,
            resource_bits: read_map(&mut reader)?,
            events: read_map(&mut reader)?,
            probes: read_map(&mut reader)?,
            htn_facts: read_map(&mut reader)?,
            htn_tasks: read_map(&mut reader)?,
            crowd_archetypes: read_map(&mut reader)?,
            crowd_actions: read_map(&mut reader)?,
        };
        reader.finish()?;
        Ok(table)
    }
}

#[cfg(feature = "alloc")]
pub(crate) trait SymbolId: Copy + Ord {
    type Raw: Copy;
    fn raw(self) -> Self::Raw;
    fn from_raw(key: Self::Raw) -> Self;
    fn write(self, out: &mut Vec<u8>);
    fn read(r: &mut WireReader<'_>) -> Result<Self, WireError>;
}
#[cfg(feature = "alloc")]
macro_rules! symbol_id {
    ($key:ty,$raw:ident,$get:expr,$make:expr) => {
        impl SymbolId for $key {
            type Raw = $raw;
            fn raw(self) -> $raw {
                ($get)(self)
            }
            fn from_raw(key: $raw) -> Self {
                ($make)(key)
            }
            fn write(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.raw().to_le_bytes());
            }
            fn read(r: &mut WireReader<'_>) -> Result<Self, WireError> {
                r.$raw().map(Self::from_raw)
            }
        }
    };
}
#[cfg(feature = "alloc")]
mod ids {
    use super::*;
    use core::convert::identity;
    symbol_id!(u8, u8, identity, identity);
    symbol_id!(u16, u16, identity, identity);
    symbol_id!(u32, u32, identity, identity);
    symbol_id!(ScopeId, u16, |k: ScopeId| k.0, ScopeId);
    symbol_id!(ActionId, u16, |k: ActionId| k.0, ActionId);
    symbol_id!(
        CooldownGroupId,
        u16,
        |k: CooldownGroupId| k.0,
        CooldownGroupId
    );
    symbol_id!(PoolId, u16, |k: PoolId| k.0, PoolId);
    symbol_id!(InputKey, u16, |k: InputKey| k.0, InputKey);
}
#[cfg(feature = "alloc")]
fn write_map<K: SymbolId>(out: &mut Vec<u8>, map: &BTreeMap<K, String>) -> Result<(), CookError> {
    let count = u32::try_from(map.len()).map_err(|_| CookError::CapacityExceeded)?;
    out.extend_from_slice(&count.to_le_bytes());
    for (&key, name) in map {
        key.write(out);
        let len = u32::try_from(name.len()).map_err(|_| CookError::CapacityExceeded)?;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
    }
    Ok(())
}
#[cfg(feature = "alloc")]
fn read_map<K: SymbolId>(r: &mut WireReader<'_>) -> Result<BTreeMap<K, String>, WireError> {
    let count = r.count()?;
    if count > r.remaining() / (4 + size_of::<K::Raw>()) {
        return Err(WireError::OutOfBounds);
    }
    let mut map = BTreeMap::new();
    for _ in 0..count {
        let key = K::read(r)?;
        if let Some((&last, _)) = map.last_key_value()
            && key <= last
        {
            return Err(if key == last {
                WireError::DuplicateKind
            } else {
                WireError::Unsorted
            });
        }
        let len = r.count()?;
        let name = core::str::from_utf8(r.bytes(len)?).map_err(|_| WireError::InvalidFlags)?;
        map.insert(key, String::from(name));
    }
    Ok(map)
}

#[cfg(feature = "serde")]
pub(crate) mod symbol_map {
    use super::*;
    use core::str::FromStr;
    use serde::{
        Deserialize, Deserializer, Serialize, Serializer,
        de::{Error, MapAccess, Visitor},
    };
    pub fn serialize<K: SymbolId, S: Serializer>(
        map: &BTreeMap<K, String>,
        s: S,
    ) -> Result<S::Ok, S::Error>
    where
        K::Raw: Serialize,
    {
        s.collect_map(map.iter().map(|(k, v)| (k.raw(), v)))
    }
    pub fn deserialize<'de, K: SymbolId, D: Deserializer<'de>>(
        d: D,
    ) -> Result<BTreeMap<K, String>, D::Error>
    where
        K::Raw: Deserialize<'de> + FromStr + core::fmt::Display,
    {
        // Read textual IDs before numeric conversion so aliases such as "00" and
        // "0" collide even in formats that reject leading zeros in integer keys.
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Key<T> {
            Number(T),
            Text(String),
        }
        struct Unique<K>(bool, core::marker::PhantomData<K>);
        impl<'de, K: SymbolId> Visitor<'de> for Unique<K>
        where
            K::Raw: Deserialize<'de> + FromStr + core::fmt::Display,
        {
            type Value = BTreeMap<K, String>;
            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("unique symbol IDs")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut result = BTreeMap::new();
                loop {
                    let key = if self.0 {
                        match map.next_key::<Key<K::Raw>>()? {
                            Some(Key::Text(s)) => s.parse().map_err(|_| {
                                A::Error::custom(format!("invalid symbol ID '{s}'"))
                            })?,
                            Some(Key::Number(id)) => id,
                            None => break,
                        }
                    } else if let Some(id) = map.next_key()? {
                        id
                    } else {
                        break;
                    };
                    if result.insert(K::from_raw(key), map.next_value()?).is_some() {
                        return Err(A::Error::custom(format!("duplicate symbol ID {key}")));
                    }
                }
                Ok(result)
            }
        }
        let human_readable = d.is_human_readable();
        d.deserialize_map(Unique(human_readable, core::marker::PhantomData))
    }
}

#[cfg(all(test, feature = "alloc"))]
#[test]
fn positioned_trace_and_intent_preserve_vantage_and_entity() {
    use krisix::prelude::*;
    let target = TargetKey::positioned(
        CellKey {
            chunk_x: -1,
            chunk_y: 2,
            floor: 3,
            local_x: 4,
            local_y: 5,
        },
        42,
    );
    let mut symbols = DebugSymbolTable::default();
    symbols.actions.insert(ActionId(0), "aim".into());
    let slot = IntentSlot {
        target,
        ..Default::default()
    };
    let trace = symbols.hydrate_trace(TraceEvent {
        tick: Tick(1),
        agent: slot.key.agent,
        stage_id: StageId::ReadOnlyProposals,
        detail: TraceDetail::ProposalWon {
            channel: slot.key.channel,
            action: slot.action,
            target,
            utility: UtilityValue::ONE,
        },
    });
    for text in [
        trace.summary,
        symbols.hydrate_intent_event(IntentEvent::Enter(slot, EffectDelivery::Continuous)),
    ] {
        assert!(
            text.contains("aim")
                && text.contains("Positioned")
                && text.contains("local_x: 4")
                && text.contains("entity: 42"),
            "{text}"
        );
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
            ("group_slots", Node::Pairs(vec![(5, "shared")])),
            ("cooldown_groups", Node::Pairs(vec![(2, "skills")])),
            ("inputs", Node::Pairs(vec![(6, "hp")])),
            ("channels", Node::Pairs(vec![(7, "extra")])),
            ("resource_bits", Node::Pairs(vec![(7, "extra")])),
            ("events", Node::Pairs(vec![(7, "extra")])),
            ("probes", Node::Pairs(vec![(7, "extra")])),
            ("htn_facts", Node::Pairs(vec![(7, "extra")])),
            ("htn_tasks", Node::Pairs(vec![(7, "extra")])),
            ("crowd_archetypes", Node::Pairs(vec![(7, "extra")])),
            ("crowd_actions", Node::Pairs(vec![(7, "extra")])),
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
            "group_slots",
            "cooldown_groups",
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
