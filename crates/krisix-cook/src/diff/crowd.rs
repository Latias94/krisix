//! Crowd v1 stores fixed-width optional fields and three sorted identity streams.
use super::*;
use krisix::identity::AgentId;
use krisix_crowd::{CrowdActionId, CrowdGroup};

impl Walk<'_, '_, '_> {
    pub(super) fn crowd_state(&mut self) -> ResultWire {
        let hashes = self.field("config_hash", digest)?;
        self.bind_symbols(hashes, self.options.symbols_crowd_config_hash);
        self.field("canonical_digest", digest)?;
        self.field("min_next_tick", Reader::u64)?;
        let live = self.count("live_count")?;
        let orders = self.count("order_count")?;
        let cadences = self.count("cadence_count")?;
        self.keyed("group_order", "AgentId", orders, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.symbol("action", Reader::u16, |s, i| {
                s.crowd_actions.get(&i).map(String::as_str)
            })?;
            w.field("priority", Reader::u16)?;
            w.field("utility", float)?;
            Ok(())
        })?;
        self.keyed("group_cadences", "CrowdGroup", cadences, group, |w| {
            w.read(group)?;
            w.field("period", Reader::u32)?;
            w.field("phase", Reader::u32)?;
            Ok(())
        })?;
        self.keyed("unit", "CrowdUnitId", live, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.field("group", group)?;
            w.symbol("archetype", Reader::u16, |s, i| {
                s.crowd_archetypes.get(&i).map(String::as_str)
            })?;
            w.field("sleeping", Reader::bool)?;
            w.symbol(
                "active_action",
                |r| match (r.bool()?, r.u16()?) {
                    (true, n) => Ok(Some(CrowdActionId(n))),
                    (false, 0) => Ok(None),
                    _ => Err(WireError::InvalidFlags),
                },
                |s, id| s.crowd_actions.get(&id?.0).map(String::as_str),
            )?;
            w.field("commit_until", Reader::u64)?;
            w.field("cooldown_until", Reader::u64)?;
            Ok(())
        })
    }
}

fn group(r: &mut Reader<'_>) -> ResultWire<CrowdGroup> {
    match (r.bool()?, r.u64()?) {
        (true, n) => Ok(CrowdGroup::Regiment(AgentId(n))),
        (false, 0) => Ok(CrowdGroup::Independent),
        _ => Err(WireError::InvalidFlags),
    }
}
