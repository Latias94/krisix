//! CORE v1 in the order used by wire_codec::write_snapshot.
use super::*;

impl<'a, 'sym> Walk<'a, '_, 'sym> {
    pub(super) fn core(&mut self, symbols: Option<&'sym DebugSymbolTable>) -> ResultWire {
        let hashes = self.field("brain_hash", digest)?;
        self.symbols = match self.options.symbols_brain_hash {
            Some(expected) => hashes.map(|hash| symbols.filter(|_| hash == Some(Digest(expected)))),
            None if hashes[0] == hashes[1] => [symbols; 2],
            None => [None; 2],
        };
        self.field("canonical_digest", digest)?;
        for path in [
            "max_leases",
            "mandatory.max_feedback",
            "mandatory.max_events_and_invalidations",
            "mandatory.max_due_deadlines",
            "mandatory.max_expiring_leases",
            "mandatory.max_extension_mandatory",
        ] {
            self.field(path, Reader::u32)?;
        }
        for path in [
            "min_next_tick",
            "next_activation_id",
            "next_execution_id",
            "next_lease_id",
        ] {
            self.field(path, Reader::u64)?;
        }
        let channels = self
            .field("num_channels", Reader::u8)?
            .map(|v| usize::from(v.unwrap_or_default()));
        let transient = self.count("transient_stride")?;
        let persistent = self.count("persistent_stride")?;
        let cooldown = self.count("cooldown_stride")?;
        let waiting = self.count("waiting_age_stride")?;
        let agents = self.count("agent_count")?;
        self.keyed("agent", "AgentId", agents, Reader::u64, |w| {
            w.read(Reader::u64)?;
            w.field("phase", Reader::u32)?;
            w.field("cadence_period", Reader::u32)?;
            let symbols = w.symbols;
            let scopes = w.read(|r| Ok(ScopeId(r.u16()?)))?;
            w.compare("scope", scopes, |out, side, v| {
                named(out, v, symbols[side].and_then(|s| s.scope_name(v)))
            });
            w.field("activation_id", Reader::u64)?;
            w.field("last_optional_tick", Reader::u64)?;
            w.field("sleeping", Reader::bool)?;
            w.indexed("channel", channels, Self::execution)?;
            w.slots(
                "transient",
                transient,
                value,
                DebugSymbolTable::transient_slot_name,
            )?;
            w.slots(
                "persistent",
                persistent,
                value,
                DebugSymbolTable::persistent_slot_name,
            )?;
            w.slots("cooldown", cooldown, Reader::u64, |s, i| {
                s.action_name(ActionId(i))
            })?;
            w.slots("waiting_age", waiting, Reader::u32, |s, i| {
                s.pool_name(PoolId(i))
            })
        })?;
        let leases = self.count("lease_count")?;
        self.keyed("leases", "LeaseId", leases, Reader::u64, |w| {
            w.read(Reader::u64)?;
            let symbols = w.symbols;
            let pools = w.read(|r| Ok(PoolId(r.u16()?)))?;
            w.compare("pool", pools, |out, side, v| {
                named(out, v, symbols[side].and_then(|s| s.pool_name(v)))
            });
            w.field("slot", |r| optional(r, Reader::u32))?;
            w.feedback_key("owner.")?;
            w.field("expires_at", Reader::u64)?;
            Ok(())
        })?;
        self.queue("pending_feedback", |w| {
            w.feedback_key("key.")?;
            w.field("status", |r| label(r, &["Running", "Success", "Failure"]))?;
            Ok(())
        })?;
        self.queue("pending_events", |w| {
            w.field("agent", Reader::u64)?;
            w.field("event_code", Reader::u32)?;
            Ok(())
        })?;
        self.queue("pending_invalidations", |w| {
            w.field("agent", Reader::u64)?;
            w.field("channel", |r| optional(r, Reader::u8))?;
            Ok(())
        })?;
        self.queue("pending_ext_mandatory", |w| {
            w.field("agent", Reader::u64)?;
            w.field("tag", Reader::u32)?;
            Ok(())
        })?;
        self.queue("pending_external_proposals", Self::proposal)?;
        self.queue("committed_events", Self::event)
    }

    fn slots<T: fmt::Debug + Eq>(
        &mut self,
        name: &str,
        counts: Counts,
        decode: impl Fn(&mut Reader<'a>) -> ResultWire<T>,
        lookup: fn(&DebugSymbolTable, u16) -> Option<&str>,
    ) -> ResultWire {
        let symbols = self.symbols;
        for i in 0..self.extent(counts) {
            self.branch(counts.map(|n| i < n), |w| {
                let pair = w.read(&decode)?;
                w.compare(format_args!("{name}[{i}]"), pair, |out, side, v| {
                    named(
                        out,
                        v,
                        symbols[side].and_then(|s| lookup(s, u16::try_from(i).ok()?)),
                    )
                });
                Ok(())
            })?;
        }
        Ok(())
    }
    fn execution(&mut self) -> ResultWire {
        let active = self.field("active", Reader::bool)?;
        self.branch(present(active), |w| {
            w.field("execution_id", Reader::u64)?;
            w.field("activation_id", Reader::u64)?;
            w.action()?;
            w.field("target", Reader::target)?;
            w.field("resources", Reader::u32)?;
            w.field("priority", Reader::u16)?;
            w.field("started_tick", Reader::u64)?;
            w.field("commit_until", Reader::u64)?;
            w.field("deadline", |r| optional(r, Reader::u64))?;
            w.field("lease_id", Reader::u64)?;
            Ok(())
        })
    }
    fn queue(&mut self, name: &str, body: fn(&mut Self) -> ResultWire) -> ResultWire {
        let counts = self.count(&format!("{name}.len"))?;
        self.indexed(name, counts, body)
    }
    pub(super) fn feedback_key(&mut self, key: &str) -> ResultWire {
        self.field(format_args!("{key}agent"), Reader::u64)?;
        self.field(format_args!("{key}activation"), Reader::u64)?;
        self.field(format_args!("{key}channel"), Reader::u8)?;
        self.field(format_args!("{key}execution"), Reader::u64)?;
        Ok(())
    }
    fn proposal(&mut self) -> ResultWire {
        self.field("agent", Reader::u64)?;
        self.field("channel", Reader::u8)?;
        self.action()?;
        self.field("target", Reader::target)?;
        self.field("priority", Reader::u16)?;
        self.field("resources", Reader::u32)?;
        self.field("utility", float)?;
        self.field("is_incumbent", Reader::bool)?;
        let symbols = self.symbols;
        let pools = self.read(|r| optional(r, |r| Ok(PoolId(r.u16()?))))?;
        self.compare("quota_pool", pools, |out, side, v| match v {
            None => out.write_str("None"),
            Some(p) => named(out, p, symbols[side].and_then(|s| s.pool_name(p))),
        });
        self.field("quota_lease_ticks", Reader::u32)?;
        Ok(())
    }
    fn event(&mut self) -> ResultWire {
        let tags = self.field("kind", |r| label(r, &["Enter", "Exit"]))?;
        self.feedback_key("key.")?;
        self.branch(tags.map(|v| v == Some("Enter")), |w| {
            w.action()?;
            w.field("target", Reader::target)?;
            w.field("resources", Reader::u32)?;
            let delivery = w.field("delivery", |r| {
                label(
                    r,
                    &["Continuous", "DeduplicatedEdge", "DeferredUntilSettlement"],
                )
            })?;
            w.branch(delivery.map(|v| v == Some("DeduplicatedEdge")), |w| {
                w.field("effect_id", Reader::u64)?;
                Ok(())
            })
        })?;
        self.branch(tags.map(|v| v == Some("Exit")), |w| {
            w.field("reason", |r| {
                label(r, &["Success", "Failure", "Preempted", "Invalidated"])
            })?;
            Ok(())
        })
    }
}
