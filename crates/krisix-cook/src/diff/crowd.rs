//! Crowd v1 stores fixed-width optional fields and two sorted identity streams.
use super::*;
use krisix::identity::AgentId;
use krisix_crowd::{CrowdActionId, CrowdGroup};

impl Walk<'_, '_, '_> {
    pub(super) fn crowd_state(&mut self) -> ResultWire {
        self.field("config_hash", digest)?;
        self.field("canonical_digest", digest)?;
        self.field("min_next_tick", Reader::u64)?;
        let live = self.count("live_count")?;
        let orders = self.count("order_count")?;
        self.keyed("group_order", "AgentId", orders, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.field("action", Reader::u16)?;
            w.field("priority", Reader::u16)?;
            w.field("utility", float)?;
            Ok(())
        })?;
        self.keyed("unit", "CrowdUnitId", live, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.field("group", |r| match (r.bool()?, r.u64()?) {
                (true, n) => Ok(CrowdGroup::Regiment(AgentId(n))),
                (false, 0) => Ok(CrowdGroup::Independent),
                _ => Err(WireError::InvalidFlags),
            })?;
            w.field("archetype", Reader::u16)?;
            w.field("sleeping", Reader::bool)?;
            w.field("active_action", |r| match (r.bool()?, r.u16()?) {
                (true, n) => Ok(Some(CrowdActionId(n))),
                (false, 0) => Ok(None),
                _ => Err(WireError::InvalidFlags),
            })?;
            w.field("commit_until", Reader::u64)?;
            w.field("cooldown_until", Reader::u64)?;
            Ok(())
        })
    }
}
