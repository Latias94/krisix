//! CORE v1 in the order used by wire_codec::write_snapshot.
use super::*;

impl<'a> Walk<'a, '_, '_> {
    pub(super) fn core(&mut self) -> ResultWire {
        let hashes = self.field("brain_hash", digest)?;
        self.bind_symbols(hashes, self.options.symbols_brain_hash);
        self.core_symbols = self.symbols;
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
            w.field("group", Reader::u32)?;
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
            let mut index = 0u8;
            w.indexed("channel", channels, |w| {
                w.execution(index)?;
                index += 1;
                Ok(())
            })?;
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
        let stride = self.count("group_stride")?;
        let groups = self.count("group_count")?;
        self.keyed("groups", "GroupId", groups, Reader::u32, |w| {
            w.read(Reader::u32)?;
            w.slots(
                "group_slot",
                stride,
                value,
                DebugSymbolTable::group_slot_name,
            )
        })?;
        let leases = self.count("lease_count")?;
        self.keyed("leases", "LeaseId", leases, Reader::u64, |w| {
            w.read(Reader::u64)?;
            let symbols = w.symbols;
            let pools = w.read(|r| Ok(PoolId(r.u16()?)))?;
            w.compare("pool", pools, |out, side, v| {
                named(out, v, symbols[side].and_then(|s| s.pool_name(v)))
            });
            w.field("group", |r| optional(r, Reader::u32))?;
            w.field("target", Reader::target)?;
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
            w.symbol("event_code", Reader::u32, |s, id| {
                s.events.get(&id).map(String::as_str)
            })?;
            Ok(())
        })?;
        self.queue("pending_invalidations", |w| {
            w.field("agent", Reader::u64)?;
            w.symbol(
                "channel",
                |r| optional(r, Reader::u8),
                |s, id| s.channels.get(&id?).map(String::as_str),
            )?;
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

    pub(super) fn slots<T: fmt::Debug + Eq>(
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
    fn resources(&mut self) -> ResultWire {
        let symbols = self.symbols;
        let masks = self.read(Reader::u32)?;
        self.compare("resources", masks, |out, side, v| {
            write!(out, "{v}")?;
            if let Some(s) = symbols[side] {
                for name in s.resources(v) {
                    write!(out, " ({name:?})")?;
                }
            }
            Ok(())
        });
        Ok(())
    }
    fn execution(&mut self, index: u8) -> ResultWire {
        let active = self.read(Reader::bool)?;
        let symbols = self.symbols;
        self.compare("active", active, |out, side, v| {
            named(
                out,
                v,
                symbols[side].and_then(|s| s.channels.get(&index).map(String::as_str)),
            )
        });
        self.branch(present(active), |w| {
            w.field("execution_id", Reader::u64)?;
            w.field("activation_id", Reader::u64)?;
            w.channel_action(Some(index))?;
            w.field("target", Reader::target)?;
            w.resources()?;
            w.field("priority", Reader::u16)?;
            w.field("started_tick", Reader::u64)?;
            w.field("commit_until", Reader::u64)?;
            w.field("deadline", |r| optional(r, Reader::u64))?;
            let first = w.field("lease_ids[0]", Reader::u64)?;
            let second = w.field("lease_ids[1]", Reader::u64)?;
            for (a, b) in first.into_iter().zip(second) {
                if let (Some(a), Some(b)) = (a, b)
                    && b != 0
                    && (a == 0 || a >= b)
                {
                    return Err(WireError::InvalidFlags);
                }
            }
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
        let symbols = self.core_symbols;
        let channels = self.read(Reader::u8)?;
        self.compare(format_args!("{key}channel"), channels, |out, side, id| {
            named(
                out,
                id,
                symbols[side].and_then(|s| s.channels.get(&id).map(String::as_str)),
            )
        });
        self.field(format_args!("{key}execution"), Reader::u64)?;
        Ok(())
    }
    fn proposal(&mut self) -> ResultWire {
        self.field("agent", Reader::u64)?;
        self.symbol("channel", Reader::u8, |s, id| {
            s.channels.get(&id).map(String::as_str)
        })?;
        self.action()?;
        self.field("target", Reader::target)?;
        self.field("priority", Reader::u16)?;
        self.resources()?;
        self.field("utility", float)?;
        self.field("is_incumbent", Reader::bool)?;
        let symbols = self.symbols;
        let bindings = self.read(|r| {
            krisix::quota::QuotaBindings::from_raw_pair([r.u16()?, r.u16()?])
                .map_err(|_| WireError::InvalidFlags)
        })?;
        for (label, pools) in [
            ("quota_pool", bindings.map(|b| b.map(|v| v.first()))),
            (
                "secondary_quota_pool",
                bindings.map(|b| b.map(|v| v.second())),
            ),
        ] {
            self.compare(label, pools, |out, side, v| match v {
                None => out.write_str("None"),
                Some(p) => named(out, p, symbols[side].and_then(|s| s.pool_name(p))),
            });
        }
        self.field("quota_lease_ticks", Reader::u32)?;
        Ok(())
    }
    fn event(&mut self) -> ResultWire {
        let tags = self.field("kind", |r| label(r, &["Enter", "Exit"]))?;
        self.feedback_key("key.")?;
        self.branch(tags.map(|v| v == Some("Enter")), |w| {
            w.action()?;
            w.field("target", Reader::target)?;
            w.resources()?;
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
