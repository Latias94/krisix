//! Preallocated local rollback slots sharing versioned page and ID handles.
use super::wire_section::{cadence_record, order_record, state_hasher, unit_record};
use super::*;
/// Storage for a rollback slot. No per-unit index copy is required.
#[derive(Debug)]
pub struct CrowdSnapshotBuffers<'s> {
    /// Live slot bitmap.
    pub alive_bits: &'s mut [u64],
    /// Sleeping slot bitmap.
    pub sleep_bits: &'s mut [u64],
    /// Active page handles.
    pub unit_pages: &'s mut [u32],
    /// Sorted projected orders.
    pub group_orders: &'s mut [(AgentId, CrowdGroupOrder)],
    /// Sorted overrides, sized by [CrowdWorldConfig::cadence_capacity].
    pub group_cadences: &'s mut [(CrowdGroup, CrowdGroupCadence)],
}

/// A retained rollback slot. Recycle it with its owning world before dropping it.
#[derive(Debug)]
#[must_use = "call CrowdWorld::recycle before dropping a retained snapshot to release pool slots"]
pub struct CrowdSnapshot<'s> {
    alive_bits: MutBuf<'s, u64>,
    sleep_bits: MutBuf<'s, u64>,
    unit_pages: MutBuf<'s, u32>,
    group_orders: MutBuf<'s, (AgentId, CrowdGroupOrder)>,
    group_cadences: MutBuf<'s, (CrowdGroup, CrowdGroupCadence)>,
    config_hash: [u8; 32],
    digest: Option<[u8; 32]>,
    pool_id: u64,
    valid: bool,
    min_next_tick: Tick,
    live_count: usize,
    index_handle: u32,
    order_count: usize,
    cadence_count: usize,
}

impl<'s> CrowdSnapshot<'s> {
    /// Construct an empty slot using the dimensions of the owning world.
    pub fn from_buffers(
        cfg: CrowdWorldConfig,
        b: CrowdSnapshotBuffers<'s>,
    ) -> Result<Self, CrowdError> {
        cfg.index_len()?;
        Ok(Self::empty(
            borrow(b.alive_bits, cfg.bitmap_words())?,
            borrow(b.sleep_bits, cfg.bitmap_words())?,
            borrow(b.unit_pages, cfg.page_count())?,
            borrow(b.group_orders, cfg.max_group_orders)?,
            borrow(b.group_cadences, cfg.cadence_capacity())?,
        ))
    }

    fn empty(
        alive_bits: MutBuf<'s, u64>,
        sleep_bits: MutBuf<'s, u64>,
        unit_pages: MutBuf<'s, u32>,
        group_orders: MutBuf<'s, (AgentId, CrowdGroupOrder)>,
        group_cadences: MutBuf<'s, (CrowdGroup, CrowdGroupCadence)>,
    ) -> Self {
        Self {
            alive_bits,
            sleep_bits,
            unit_pages,
            group_orders,
            group_cadences,
            config_hash: [0; 32],
            digest: None,
            pool_id: 0,
            valid: false,
            min_next_tick: Tick(0),
            live_count: 0,
            index_handle: 0,
            order_count: 0,
            cadence_count: 0,
        }
    }

    /// Whether this slot retains a captured version.
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Captured canonical BLAKE3 digest when captured via [CrowdWorld::capture_with_digest].
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.digest
    }
}

/// Validated local restore bound to the slot and the current pool epoch.
#[derive(Debug)]
pub struct PreparedCrowdRestore<'a, 's> {
    snap: &'a CrowdSnapshot<'s>,
    epoch: u64,
}

impl PreparedCrowdRestore<'_, '_> {
    /// Verified digest of an audited capture, or None for a lazy capture.
    pub const fn canonical_digest(&self) -> Option<[u8; 32]> {
        self.snap.canonical_digest()
    }
}

impl CrowdWorld<'_> {
    /// Reserve bitmaps, handles, projected orders and group schedules.
    #[cfg(feature = "alloc")]
    pub fn alloc_snapshot(&self) -> CrowdSnapshot<'static> {
        CrowdSnapshot::empty(
            MutBuf::owned_filled(self.cfg.bitmap_words(), 0),
            MutBuf::owned_filled(self.cfg.bitmap_words(), 0),
            MutBuf::owned_filled(self.page_count(), 0),
            MutBuf::owned_filled(self.cfg.max_group_orders, Default::default()),
            MutBuf::owned_filled(self.cfg.cadence_capacity(), Default::default()),
        )
    }

    /// Hash logical records in stable ID order, independent of physical slot assignment.
    pub fn canonical_digest(&self) -> [u8; 32] {
        self.digest.unwrap_or_else(|| {
            let mut h = state_hasher(
                self.config.config_hash(),
                self.min_next_tick,
                self.live_count,
                self.order_count,
                self.cadence_count,
            );
            for &order in &self.group_orders[..self.order_count] {
                h.update(&order_record(order));
            }
            for &entry in self.group_cadences() {
                h.update(&cadence_record(entry));
            }
            for unit in self.units_by_id() {
                h.update(&unit_record(unit));
            }
            h.finalize()
        })
    }

    /// Retain live versions for local rollback in time proportional to pages, bitmaps and group tables.
    /// Use [Self::capture_with_digest] to also compute the full-world BLAKE3 digest.
    pub fn capture(&mut self, snap: &mut CrowdSnapshot<'_>) -> Result<(), CrowdError> {
        if snap.unit_pages.len() != self.page_count()
            || snap.alive_bits.len() != self.alive_bits.len()
            || snap.group_orders.len() < self.order_count
            || snap.group_cadences.len() < self.cadence_count
        {
            return Err(CapacityExceeded);
        }
        self.indices.can_retain(self.current_index_handle)?;
        for &h in &*self.unit_pages {
            self.pages.can_retain(h)?;
        }
        if snap.valid {
            self.recycle(snap)?;
        }
        self.indices.retain(self.current_index_handle);
        for &h in &*self.unit_pages {
            self.pages.retain(h);
        }
        snap.unit_pages.copy_from_slice(&self.unit_pages);
        snap.alive_bits.copy_from_slice(&self.alive_bits);
        snap.sleep_bits.copy_from_slice(&self.sleep_bits);
        snap.group_orders[..self.order_count]
            .copy_from_slice(&self.group_orders[..self.order_count]);
        snap.order_count = self.order_count;
        snap.group_cadences[..self.cadence_count].copy_from_slice(self.group_cadences());
        snap.cadence_count = self.cadence_count;
        snap.config_hash = self.config.config_hash();
        snap.min_next_tick = self.min_next_tick;
        snap.live_count = self.live_count;
        snap.index_handle = self.current_index_handle;
        snap.digest = None;
        snap.pool_id = self.instance_id;
        snap.valid = true;
        self.bump_epoch();
        Ok(())
    }

    /// Retain the live versions AND eagerly compute the canonical BLAKE3 digest.
    ///
    /// # Errors
    ///
    /// Forwards any error from [`Self::capture`].
    pub fn capture_with_digest(&mut self, snap: &mut CrowdSnapshot<'_>) -> Result<(), CrowdError> {
        self.capture(snap)?;
        let digest = self.canonical_digest();
        self.digest = Some(digest);
        snap.digest = Some(digest);
        Ok(())
    }

    /// Release retained pages and the membership version. Empty slots are harmless.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::RestoreFailed`] if `snap` belongs to another [`CrowdWorld`] instance.
    pub fn recycle(&mut self, snap: &mut CrowdSnapshot<'_>) -> Result<(), CrowdError> {
        if !snap.valid {
            return Ok(());
        }
        if snap.pool_id != self.instance_id {
            return Err(RestoreFailed);
        }
        for &h in &*snap.unit_pages {
            self.pages.release(h);
        }
        self.indices.release(snap.index_handle);
        snap.valid = false;
        snap.digest = None;
        self.bump_epoch();
        Ok(())
    }

    /// Verify ownership, references, bitmaps, orders, cadences and (when captured via
    /// [`Self::capture_with_digest`]) the full logical BLAKE3 digest.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::RestoreFailed`] if `snap` is invalid, belongs to another world, has a
    /// mismatched config hash or shape, or fails bitmap, order, cadence or digest checks. Returns
    /// [`CrowdError::CapacityExceeded`] if page/index refcounts cannot be retained safely.
    pub fn prepare_restore<'a, 's>(
        &self,
        snap: &'a CrowdSnapshot<'s>,
    ) -> Result<PreparedCrowdRestore<'a, 's>, CrowdError> {
        if !snap.valid
            || snap.pool_id != self.instance_id
            || snap.config_hash != self.config.config_hash()
            || snap.live_count > self.cfg.max_units
            || snap.order_count > self.cfg.max_group_orders
            || snap.order_count > snap.group_orders.len()
            || snap.cadence_count > self.group_cadences.len()
            || snap.cadence_count > snap.group_cadences.len()
            || snap.unit_pages.len() != self.page_count()
            || snap.alive_bits.len() != self.alive_bits.len()
            || snap.sleep_bits.len() != self.sleep_bits.len()
        {
            return Err(RestoreFailed);
        }
        self.indices.can_retain(snap.index_handle)?;
        if snap.index_handle == self.current_index_handle
            && self.indices.count(snap.index_handle) < 2
        {
            return Err(RestoreFailed);
        }
        for (p, &h) in snap.unit_pages.iter().enumerate() {
            self.pages.can_retain(h)?;
            if h == self.unit_pages[p] && self.pages.count(h) < 2 {
                return Err(RestoreFailed);
            }
        }
        let mut count = 0;
        for (&alive, &sleep) in snap.alive_bits.iter().zip(snap.sleep_bits.iter()) {
            if sleep & !alive != 0 {
                return Err(RestoreFailed);
            }
            count += alive.count_ones() as usize;
        }
        if count != snap.live_count {
            return Err(RestoreFailed);
        }
        let mut prev = None;
        for &(id, order) in &snap.group_orders[..snap.order_count] {
            if prev.is_some_and(|p| p >= id) || !self.valid_order(order) {
                return Err(RestoreFailed);
            }
            prev = Some(id);
        }
        let cadences = &snap.group_cadences[..snap.cadence_count];
        if cadences.windows(2).any(|pair| pair[0].0 >= pair[1].0)
            || cadences.iter().any(|entry| !entry.1.canonical())
        {
            return Err(RestoreFailed);
        }
        if let Some(expected) = snap.digest {
            let mut h = state_hasher(
                snap.config_hash,
                snap.min_next_tick,
                snap.live_count,
                snap.order_count,
                snap.cadence_count,
            );
            for &order in &snap.group_orders[..snap.order_count] {
                h.update(&order_record(order));
            }
            for &entry in cadences {
                h.update(&cadence_record(entry));
            }
            let mut last = None;
            for &slot in self.slots(snap.index_handle, snap.live_count) {
                let s = slot as usize;
                if s >= self.cfg.max_units || !bit(&snap.alive_bits, s) {
                    return Err(RestoreFailed);
                }
                let unit = self.page_pool[snap.unit_pages[s / PAGE] as usize]
                    .get(s % PAGE, bit(&snap.sleep_bits, s));
                if last.is_some_and(|id| id >= unit.id) || !self.valid_unit(unit) {
                    return Err(RestoreFailed);
                }
                last = Some(unit.id);
                h.update(&unit_record(unit));
            }
            if expected != h.finalize() {
                return Err(RestoreFailed);
            }
        }
        Ok(PreparedCrowdRestore {
            snap,
            epoch: self.pool_epoch,
        })
    }

    /// Install a validated version without consuming the retained slot.
    ///
    /// # Panics
    ///
    /// Panics if `prepared` belongs to another [`CrowdWorld`] instance or a stale pool epoch.
    pub fn publish_restore(&mut self, prepared: PreparedCrowdRestore<'_, '_>) {
        let snap = prepared.snap;
        assert_eq!(self.instance_id, snap.pool_id);
        assert_eq!(self.pool_epoch, prepared.epoch);
        for (current, &saved) in self.unit_pages.iter_mut().zip(snap.unit_pages.iter()) {
            self.pages.retain(saved);
            self.pages.release(*current);
            *current = saved;
        }
        self.indices.retain(snap.index_handle);
        self.indices.release(self.current_index_handle);
        self.current_index_handle = snap.index_handle;
        self.alive_bits.copy_from_slice(&snap.alive_bits);
        self.sleep_bits.copy_from_slice(&snap.sleep_bits);
        self.group_orders[..snap.order_count]
            .copy_from_slice(&snap.group_orders[..snap.order_count]);
        self.order_count = snap.order_count;
        self.group_cadences[..snap.cadence_count]
            .copy_from_slice(&snap.group_cadences[..snap.cadence_count]);
        self.cadence_count = snap.cadence_count;
        self.live_count = snap.live_count;
        self.min_next_tick = snap.min_next_tick;
        self.invalidate();
        self.digest = snap.digest;
    }

    /// Single-runtime snapshot restore convenience ([`Self::prepare_restore`] then
    /// [`Self::publish_restore`]).
    ///
    /// For multi-subsystem atomic rollback, call [`Self::prepare_restore`] on every participant
    /// before publishing any of them.
    ///
    /// # Errors
    ///
    /// Forwards any error from [`Self::prepare_restore`] without mutating live state.
    pub fn restore(&mut self, snap: &CrowdSnapshot<'_>) -> Result<(), CrowdError> {
        let prepared = self.prepare_restore(snap)?;
        self.publish_restore(prepared);
        Ok(())
    }
}

#[cfg(all(test, feature = "alloc"))]
#[test]
fn restore_rejects_malformed_lazy_cadences_and_changed_audited_cadences() -> Result<(), CrowdError>
{
    use crate::no_std_tests::{ACTION, ARCH, AXIS};
    let _fp = verim::fp_guard::DeterministicFpGuard::enter();
    let config = CompiledCrowdConfig::bind(CrowdConfigSpec {
        archetypes: &[ARCH],
        archetype_actions: &[ACTION.id],
        actions: &[ACTION],
        considerations: &[AXIS],
        lut_table: &[],
    })?;
    let mut world = CrowdWorld::new_owned(&config, CrowdWorldConfig::new(1, 2, 0))?;
    let mut snap = world.alloc_snapshot();
    let cadence = CrowdGroupCadence {
        period: 3,
        phase: 1,
    };
    world.set_group_cadence(CrowdGroup::Independent, cadence)?;
    world.set_group_cadence(CrowdGroup::Regiment(AgentId(0)), cadence)?;
    world.capture(&mut snap)?;
    snap.group_cadences.swap(0, 1);
    assert_eq!(world.prepare_restore(&snap).unwrap_err(), RestoreFailed);
    snap.group_cadences.swap(0, 1);
    snap.group_cadences[0].1 = CrowdGroupCadence::default();
    assert_eq!(world.prepare_restore(&snap).unwrap_err(), RestoreFailed);
    snap.group_cadences[0].1 = CrowdGroupCadence {
        period: 2,
        phase: 2,
    };
    assert_eq!(world.prepare_restore(&snap).unwrap_err(), RestoreFailed);
    world.capture_with_digest(&mut snap)?;
    snap.group_cadences[0].1.phase = 0;
    assert_eq!(world.prepare_restore(&snap).unwrap_err(), RestoreFailed);
    world.recycle(&mut snap)
}
