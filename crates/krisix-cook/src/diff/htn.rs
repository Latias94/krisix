//! HTN v1. Planner-set members have independent length bounds.
use super::*;

impl<'a> Reader<'a> {
    fn member(&mut self) -> ResultWire<Self> {
        let len = self.u32()? as usize;
        Ok(Reader(self.take(len)?))
    }
}

impl<'a> Walk<'a, '_, '_> {
    pub(super) fn planner_set(&mut self) -> ResultWire {
        let counts = self.count("count")?;
        self.field("set_digest", Reader::digest)?;
        self.keyed(
            "planner",
            "AgentId",
            counts,
            |r| {
                let mut planner = r.member()?;
                planner.take(64)?;
                planner.u64()
            },
            |w| {
                let members = w.read(Reader::member)?.map(|r| r.unwrap_or(Reader(&[])));
                let outer = core::mem::replace(&mut w.readers, members);
                w.planner()?;
                w.eof()?;
                w.readers = outer;
                Ok(())
            },
        )
    }

    pub(super) fn planner(&mut self) -> ResultWire {
        self.field("domain_hash", Reader::digest)?;
        self.field("canonical_digest", Reader::digest)?;
        self.field("agent", Reader::u64)?;
        self.field("limits.max_depth", Reader::u16)?;
        for name in [
            "max_frames",
            "max_facts",
            "max_expansions",
            "max_plan_steps",
            "max_undo_entries",
        ] {
            self.field(format_args!("limits.{name}"), Reader::u32)?;
        }
        let facts = self.count("fact_count")?;
        self.sequence("committed_facts", facts, Reader::value)?;
        let active = self.field("has_active_plan", Reader::flag)?;
        self.branch(present(active), |w| {
            w.field("active_root", Reader::u16)?;
            let steps = w.count("active_plan_len")?;
            w.field("active_cursor", Reader::u32)?;
            let paused = w.field("active_is_paused", Reader::flag)?;
            let in_flight = w.field("active_step_in_flight", Reader::flag)?;
            w.branch(present(in_flight), |w| w.feedback_key("active_step_key."))?;
            w.field("active_invalidated_awaiting_settlement", Reader::flag)?;
            w.indexed("active_plan", steps, Self::step)?;
            let mtr = w.count("active_mtr_len")?;
            w.sequence("active_mtr", mtr, Reader::u16)?;
            w.branch(present(paused), |w| {
                w.stack("active_pause_tail_len", "active_pause_tail")
            })
        })?;
        let staged = self.field("has_staged_plan", Reader::flag)?;
        self.branch(present(staged), |w| {
            w.field("staged_root", Reader::u16)?;
            w.field("staged_completed_tick", Reader::u64)?;
            let steps = w.count("staged_plan_len")?;
            w.field("staged_preserves_active_mtr", Reader::flag)?;
            let paused = w.field("staged_is_paused", Reader::flag)?;
            w.indexed("staged_plan", steps, Self::step)?;
            let mtr = w.count("staged_mtr_len")?;
            w.sequence("staged_mtr", mtr, Reader::u16)?;
            w.branch(present(paused), |w| {
                w.stack("staged_pause_tail_len", "staged_pause_tail")
            })
        })?;
        let search = self.field("search_active", Reader::flag)?;
        self.field("search_expansions_used", Reader::u32)?;
        self.branch(present(search), |w| {
            w.field("search_phase", |r| {
                r.label(&["Decompose", "TryMethod", "Backtrack"])
            })?;
            w.field("search_root", Reader::u16)?;
            w.field("search_strict_mtr", Reader::flag)?;
            w.field("search_is_pause_resume", Reader::flag)?;
            w.field("search_deadline", Reader::u64)?;
            w.sequence("shadow_facts", facts, Reader::value)?;
            let undo = w.count("undo_len")?;
            w.indexed("undo_stack", undo, |w| {
                w.field("key", Reader::u16)?;
                w.field("prev", Reader::value)?;
                Ok(())
            })?;
            let frames = w.count("frame_len")?;
            w.indexed("frames", frames, |w| {
                for name in ["compound_task", "next_method_offset", "depth"] {
                    w.field(name, Reader::u16)?;
                }
                for name in ["undo_mark", "plan_mark", "mtr_mark"] {
                    w.field(name, Reader::u32)?;
                }
                w.stack("saved_tail_len", "saved_tail")
            })?;
            w.stack("task_stack_len", "task_stack")?;
            let working = w.count("working_plan_len")?;
            w.indexed("working_plan", working, Self::step)?;
            let mtr = w.count("working_mtr_len")?;
            w.sequence("working_mtr", mtr, Reader::u16)
        })?;
        self.field("last_outcome", |r| {
            r.optional(|r| {
                r.label(&[
                    "Ready",
                    "Pending",
                    "NoPlan",
                    "Rejected",
                    "BudgetExhausted",
                    "ExpansionLimitReached",
                    "CapacityExceeded",
                    "Invalidated",
                ])
            })
        })?;
        Ok(())
    }
    fn step(&mut self) -> ResultWire {
        self.field("task", Reader::u16)?;
        self.action()?;
        self.field("target", Reader::target)?;
        Ok(())
    }
    fn stack(&mut self, length: &str, name: &str) -> ResultWire {
        let count = self.count(length)?;
        self.indexed(name, count, |w| {
            w.field("task", Reader::u16)?;
            w.field("depth", Reader::u16)?;
            Ok(())
        })
    }
}
