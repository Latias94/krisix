//! Debug symbol table mapping numeric brain identifiers to authored names.

#[cfg(feature = "alloc")]
use alloc::{collections::BTreeMap, string::String};

#[cfg(feature = "alloc")]
use krisix::identity::{ActionId, InputKey, PoolId, ScopeId};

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
}
