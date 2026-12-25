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
        let summary = format!(
            "tick={} agent={} stage={} scope={} action={}",
            event.tick.0,
            event.agent.0,
            stage,
            scope_name.as_deref().unwrap_or("-"),
            action_name.as_deref().unwrap_or("-"),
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
impl<'de> serde::Deserialize<'de> for DebugSymbolTable {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TableVisitor;
        impl<'de> serde::de::Visitor<'de> for TableVisitor {
            type Value = DebugSymbolTable;

            fn expecting(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                f.write_str("a map representing DebugSymbolTable")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut table = DebugSymbolTable::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "scopes" => {
                            let raw: BTreeMap<u16, String> = map.next_value()?;
                            table.scopes = raw.into_iter().map(|(k, v)| (ScopeId(k), v)).collect();
                        }
                        "actions" => {
                            let raw: BTreeMap<u16, String> = map.next_value()?;
                            table.actions =
                                raw.into_iter().map(|(k, v)| (ActionId(k), v)).collect();
                        }
                        "quota_pools" => {
                            let raw: BTreeMap<u16, String> = map.next_value()?;
                            table.quota_pools =
                                raw.into_iter().map(|(k, v)| (PoolId(k), v)).collect();
                        }
                        "transient_slots" => {
                            table.transient_slots = map.next_value()?;
                        }
                        "persistent_slots" => {
                            table.persistent_slots = map.next_value()?;
                        }
                        "inputs" => {
                            let raw: BTreeMap<u16, String> = map.next_value()?;
                            table.inputs = raw.into_iter().map(|(k, v)| (InputKey(k), v)).collect();
                        }
                        _ => {
                            let _ = map.next_value::<serde::de::IgnoredAny>()?;
                        }
                    }
                }
                Ok(table)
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
