//! HTN v1. Planner-set members have independent length bounds.
use super::*;

fn member<'a>(r: &mut Reader<'a>) -> ResultWire<&'a [u8]> {
    let len = r.count()?;
    // Oversized members are out of bounds even if the end offset overflows on wasm32.
    r.bytes(len).map_err(|_| WireError::OutOfBounds)
}

impl<'a> Walk<'a, '_, '_> {
    pub(super) fn planner_set(&mut self) -> ResultWire {
        let counts = self.count("count")?;
        self.field("set_digest", digest)?;
        self.keyed(
            "planner",
            "AgentId",
            counts,
            |r| {
                let mut planner = Reader::new(member(r)?);
                planner.bytes(64)?;
                planner.u64()
            },
            |w| {
                let members = w.read(member)?.map(Option::unwrap_or_default);
                let outer = core::mem::replace(&mut w.inputs, members);
                w.planner()?;
                w.eof()?;
                w.inputs = outer;
                Ok(())
            },
        )
    }

    pub(super) fn planner(&mut self) -> ResultWire {
        let hashes = self.field("domain_hash", digest)?;
        self.bind_symbols(hashes, self.options.symbols_htn_domain_hash);
        self.field("canonical_digest", digest)?;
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
        self.slots("committed_facts", facts, value, |s, i| {
            s.htn_facts.get(&i).map(String::as_str)
        })?;
        self.field("facts_dirty_since_plan", Reader::bool)?;
        let active = self.field("has_active_plan", Reader::bool)?;
        self.branch(present(active), |w| {
            w.task("active_root")?;
            let steps = w.count("active_plan_len")?;
            w.field("active_cursor", Reader::u32)?;
            let paused = w.field("active_is_paused", Reader::bool)?;
            let in_flight = w.field("active_step_in_flight", Reader::bool)?;
            w.branch(present(in_flight), |w| w.feedback_key("active_step_key."))?;
            w.field("active_invalidated_awaiting_settlement", Reader::bool)?;
            w.indexed("active_plan", steps, Self::step)?;
            w.monitors("active_monitors", steps, paused)?;
            let mtr = w.count("active_mtr_len")?;
            w.sequence("active_mtr", mtr, Reader::u16)?;
            w.branch(present(paused), |w| {
                w.stack("active_pause_tail_len", "active_pause_tail")
            })
        })?;
        let staged = self.field("has_staged_plan", Reader::bool)?;
        self.branch(present(staged), |w| {
            w.task("staged_root")?;
            w.field("staged_completed_tick", Reader::u64)?;
            let steps = w.count("staged_plan_len")?;
            w.field("staged_preserves_active_mtr", Reader::bool)?;
            let paused = w.field("staged_is_paused", Reader::bool)?;
            w.indexed("staged_plan", steps, Self::step)?;
            w.monitors("staged_monitors", steps, paused)?;
            let mtr = w.count("staged_mtr_len")?;
            w.sequence("staged_mtr", mtr, Reader::u16)?;
            w.branch(present(paused), |w| {
                w.stack("staged_pause_tail_len", "staged_pause_tail")
            })
        })?;
        let search = self.field("search_active", Reader::bool)?;
        self.field("search_expansions_used", Reader::u32)?;
        self.branch(present(search), |w| {
            w.field("search_phase", |r| {
                label(r, &["Decompose", "TryMethod", "Backtrack"])
            })?;
            w.task("search_root")?;
            w.field("search_strict_mtr", Reader::bool)?;
            w.field("search_is_pause_resume", Reader::bool)?;
            w.field("search_deadline", Reader::u64)?;
            w.slots("shadow_facts", facts, value, |s, i| {
                s.htn_facts.get(&i).map(String::as_str)
            })?;
            let undo = w.count("undo_len")?;
            w.indexed("undo_stack", undo, |w| {
                w.symbol("key", Reader::u16, |s, i| {
                    s.htn_facts.get(&i).map(String::as_str)
                })?;
                w.field("prev", value)?;
                Ok(())
            })?;
            let frames = w.count("frame_len")?;
            w.indexed("frames", frames, |w| {
                w.task("compound_task")?;
                for name in ["next_method_offset", "depth"] {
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
            w.monitors("working_monitors", working, [None; 2])?;
            let mtr = w.count("working_mtr_len")?;
            w.sequence("working_mtr", mtr, Reader::u16)
        })?;
        self.field("last_outcome", |r| {
            optional(r, |r| {
                label(
                    r,
                    &[
                        "Ready",
                        "Pending",
                        "NoPlan",
                        "Rejected",
                        "BudgetExhausted",
                        "ExpansionLimitReached",
                        "CapacityExceeded",
                        "Invalidated",
                    ],
                )
            })
        })?;
        Ok(())
    }
    fn task(&mut self, path: &str) -> ResultWire {
        self.symbol(path, Reader::u16, |s, i| {
            s.htn_tasks.get(&i).map(String::as_str)
        })
    }
    fn monitors(&mut self, name: &str, mut rows: Counts, paused: [Option<bool>; 2]) -> ResultWire {
        for (n, p) in rows.iter_mut().zip(paused) {
            if p == Some(true) {
                *n = n.checked_add(1).ok_or(WireError::Overflow)?;
            }
        }
        self.indexed(name, rows, |w| {
            let depths = w
                .field("depth", Reader::u16)?
                .map(|v| usize::from(v.unwrap_or_default()));
            w.sequence("method", depths, Reader::u32)
        })
    }
    fn step(&mut self) -> ResultWire {
        self.task("task")?;
        self.action()?;
        self.field("target", Reader::target)?;
        Ok(())
    }
    fn stack(&mut self, length: &str, name: &str) -> ResultWire {
        let count = self.count(length)?;
        self.indexed(name, count, |w| {
            w.task("task")?;
            w.field("depth", Reader::u16)?;
            Ok(())
        })
    }
}
