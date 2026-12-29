//! Crowd v2 stores fixed-width optional fields and three sorted identity streams.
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
        let mut previous = [None; 2];
        self.indexed("group_cadences", cadences, |w| {
            for (prev, current) in previous.iter_mut().zip(w.field("group", group)?) {
                if let Some(id) = current {
                    if prev.is_some_and(|p| p >= id) {
                        return Err(WireError::Unsorted);
                    }
                    *prev = Some(id);
                }
            }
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
