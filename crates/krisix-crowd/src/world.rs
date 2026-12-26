//! Fixed-capacity world storage, membership operations and worker pipeline.
use crate::{buf::MutBuf, config::*};
use CrowdError::{CapacityExceeded, InvalidConfig, InvalidInput, InvalidState, RestoreFailed};
use core::sync::atomic::{AtomicU64, Ordering};
use krisix::{identity::AgentId, score::UtilityValue, tick::Tick};
mod pipeline;
pub use pipeline::*;
pub mod snapshot;
pub mod wire_section;

const FREE_PAGE_BIT: u32 = 0x8000_0000;
const MAX_REFS: u32 = 0x7fff_ffff;
const PAGE: usize = CROWD_PAGE_UNITS;
const WORDS_PER_PAGE: usize = PAGE / 64;
fn next_id() -> Result<u64, CrowdError> {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    let mut id = NEXT.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).ok_or(CapacityExceeded)?;
        match NEXT.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Ok(id),
            Err(current) => id = current,
        }
    }
}

/// A projected commander decision, eligible alongside local actions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrowdGroupOrder {
    /// Any action in the compiled table.
    pub action: CrowdActionId,
    /// Explicit priority for comparison and lock preemption.
    pub priority: u16,
    /// Final nonzero utility, including any host-side bonuses.
    pub utility: UtilityValue,
}

/// Logical state of one live unit.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CrowdUnitState {
    /// Stable identity.
    pub id: CrowdUnitId,
    /// Commander link.
    pub group: CrowdGroup,
    /// Local action set.
    pub archetype: CrowdArchetypeId,
    /// Current behavior or idle.
    pub active_action: Option<CrowdActionId>,
    /// First tick open to equal or lower priority challengers.
    pub commit_until: Tick,
    /// First tick open to any new action.
    pub cooldown_until: Tick,
    /// Sleeping units retain state without evaluation.
    pub sleeping: bool,
}

/// One copy-on-write structure-of-arrays block. Liveness lives outside this block.
#[derive(Debug, Clone)]
pub struct CrowdPage {
    ids: [CrowdUnitId; PAGE],
    groups: [CrowdGroup; PAGE],
    archetypes: [CrowdArchetypeId; PAGE],
    active_actions: [Option<CrowdActionId>; PAGE],
    commit_until: [Tick; PAGE],
    cooldown_until: [Tick; PAGE],
}

impl Default for CrowdPage {
    fn default() -> Self {
        Self {
            ids: [CrowdUnitId(0); PAGE],
            groups: [CrowdGroup::Independent; PAGE],
            archetypes: [CrowdArchetypeId(0); PAGE],
            active_actions: [None; PAGE],
            commit_until: [Tick(0); PAGE],
            cooldown_until: [Tick(0); PAGE],
        }
    }
}

impl CrowdPage {
    fn set(&mut self, i: usize, u: CrowdUnitState) {
        self.ids[i] = u.id;
        self.groups[i] = u.group;
        self.archetypes[i] = u.archetype;
        self.active_actions[i] = u.active_action;
        self.commit_until[i] = u.commit_until;
        self.cooldown_until[i] = u.cooldown_until;
    }

    fn get(&self, i: usize, sleeping: bool) -> CrowdUnitState {
        CrowdUnitState {
            id: self.ids[i],
            group: self.groups[i],
            archetype: self.archetypes[i],
            active_action: self.active_actions[i],
            commit_until: self.commit_until[i],
            cooldown_until: self.cooldown_until[i],
            sleeping,
        }
    }
}

/// Independent limits for live units, history and regiment orders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CrowdWorldConfig {
    /// Maximum live units.
    pub max_units: usize,
    /// Maximum simultaneous orders.
    pub max_group_orders: usize,
    /// Physical pages including active pages and rollback headroom.
    pub page_pool_slots: usize,
    /// Number of full membership versions including the active version.
    pub index_pool_slots: usize,
}

impl CrowdWorldConfig {
    /// Reserve worst-case dirty pages for each retained frame.
    pub fn new(max_units: usize, max_group_orders: usize, rollback_ring_slots: usize) -> Self {
        Self {
            max_units,
            max_group_orders,
            page_pool_slots: max_units
                .div_ceil(PAGE)
                .saturating_mul(rollback_ring_slots.saturating_add(1)),
            index_pool_slots: rollback_ring_slots.saturating_add(2).max(16),
        }
    }

    /// Active page table length.
    pub fn page_count(self) -> usize {
        self.max_units.div_ceil(PAGE)
    }

    /// Words per bitmap.
    pub fn bitmap_words(self) -> usize {
        self.max_units.div_ceil(64)
    }

    /// Total number of u32 slots across index versions.
    pub fn index_len(self) -> Result<usize, CrowdError> {
        if self.max_units == 0
            || self.max_units > u32::MAX as usize
            || self.max_group_orders > u32::MAX as usize
            || self.page_pool_slots < self.page_count()
            || self.page_pool_slots > MAX_REFS as usize
            || self.index_pool_slots == 0
            || self.index_pool_slots > MAX_REFS as usize
        {
            return Err(InvalidConfig);
        }
        let n = self
            .max_units
            .checked_mul(self.index_pool_slots)
            .ok_or(CapacityExceeded)?;
        core::alloc::Layout::array::<u32>(n).map_err(|_| CapacityExceeded)?;
        core::alloc::Layout::array::<CrowdPage>(self.page_pool_slots)
            .map_err(|_| CapacityExceeded)?;
        core::alloc::Layout::array::<(AgentId, CrowdGroupOrder)>(self.max_group_orders)
            .map_err(|_| CapacityExceeded)?;
        Ok(n)
    }
}

/// Caller-owned fixed storage. Only the requested prefixes are used.
#[derive(Debug)]
pub struct CrowdWorldBuffers<'s> {
    /// Live slot bitmap.
    pub alive_bits: &'s mut [u64],
    /// Sleeping slot bitmap.
    pub sleep_bits: &'s mut [u64],
    /// Active page handles.
    pub unit_pages: &'s mut [u32],
    /// Sorted projected orders.
    pub group_orders: &'s mut [(AgentId, CrowdGroupOrder)],
    /// Physical pages.
    pub page_pool: &'s mut [CrowdPage],
    /// Page counts and free list.
    pub page_refs: &'s mut [u32],
    /// Versioned ID index storage.
    pub index_pool: &'s mut [u32],
    /// Index counts and free list.
    pub index_refs: &'s mut [u32],
    /// Temporary spawn permutation and casualty marks.
    pub membership_scratch: &'s mut [u32],
}

#[derive(Debug)]
struct Storage<'s> {
    alive_bits: MutBuf<'s, u64>,
    sleep_bits: MutBuf<'s, u64>,
    unit_pages: MutBuf<'s, u32>,
    group_orders: MutBuf<'s, (AgentId, CrowdGroupOrder)>,
    page_pool: MutBuf<'s, CrowdPage>,
    page_refs: MutBuf<'s, u32>,
    index_pool: MutBuf<'s, u32>,
    index_refs: MutBuf<'s, u32>,
    membership_scratch: MutBuf<'s, u32>,
}

fn borrow<T>(s: &mut [T], n: usize) -> Result<MutBuf<'_, T>, CrowdError> {
    Ok(MutBuf::borrowed(s.get_mut(..n).ok_or(CapacityExceeded)?))
}

// A high bit identifies free entries. The low bits link to the next handle,
// with MAX_REFS denoting the end, so every live count has the full 31 bits.
#[derive(Debug)]
struct Pool<'s> {
    refs: MutBuf<'s, u32>,
    head: u32,
    free: usize,
}

impl<'s> Pool<'s> {
    fn new(mut refs: MutBuf<'s, u32>, active: usize) -> Self {
        let len = refs.len();
        refs[..active].fill(1);
        for i in active..len {
            refs[i] = FREE_PAGE_BIT
                | if i + 1 < len {
                    (i + 1) as u32
                } else {
                    MAX_REFS
                };
        }
        Self {
            refs,
            head: if active == len {
                MAX_REFS
            } else {
                active as u32
            },
            free: len - active,
        }
    }

    fn count(&self, h: u32) -> u32 {
        self.refs
            .get(h as usize)
            .copied()
            .filter(|r| r & FREE_PAGE_BIT == 0)
            .unwrap_or(0)
    }

    fn can_retain(&self, h: u32) -> Result<(), CrowdError> {
        match self.count(h) {
            0 => Err(RestoreFailed),
            MAX_REFS => Err(CapacityExceeded),
            _ => Ok(()),
        }
    }

    fn take(&mut self) -> u32 {
        let h = self.head;
        self.head = self.refs[h as usize] & MAX_REFS;
        self.refs[h as usize] = 1;
        self.free -= 1;
        h
    }

    fn retain(&mut self, h: u32) {
        self.refs[h as usize] += 1;
    }

    fn release(&mut self, h: u32) {
        let r = &mut self.refs[h as usize];
        *r -= 1;
        if *r == 0 {
            *r = FREE_PAGE_BIT | self.head;
            self.head = h;
            self.free += 1;
        }
    }
}

fn bit(bits: &[u64], slot: usize) -> bool {
    bits[slot / 64] & (1 << (slot % 64)) != 0
}

fn set_bit(bits: &mut [u64], slot: usize, value: bool) {
    let mask = 1 << (slot % 64);
    if value {
        bits[slot / 64] |= mask
    } else {
        bits[slot / 64] &= !mask
    }
}

/// Authoritative simulation. Plan once, run read-only batches, then prepare and publish once.
#[derive(Debug)]
pub struct CrowdWorld<'s> {
    config: CrowdConfigRef<'s>,
    cfg: CrowdWorldConfig,
    instance_id: u64,
    pool_epoch: u64,
    plan_gen: u64,
    planned_tick: Option<Tick>,
    min_next_tick: Tick,
    pages: Pool<'s>,
    indices: Pool<'s>,
    current_index_handle: u32,
    live_count: usize,
    order_count: usize,
    digest: Option<[u8; 32]>,
    alive_bits: MutBuf<'s, u64>,
    sleep_bits: MutBuf<'s, u64>,
    unit_pages: MutBuf<'s, u32>,
    group_orders: MutBuf<'s, (AgentId, CrowdGroupOrder)>,
    page_pool: MutBuf<'s, CrowdPage>,
    index_pool: MutBuf<'s, u32>,
    membership_scratch: MutBuf<'s, u32>,
}

impl<'s> CrowdWorld<'s> {
    /// Initialize an empty world in caller buffers.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidConfig`] if `cfg` dimensions are invalid, or
    /// [`CrowdError::CapacityExceeded`] if any caller slice in `b` is undersized.
    pub fn from_buffers(
        config: &'s CompiledCrowdConfig<'s>,
        cfg: CrowdWorldConfig,
        b: CrowdWorldBuffers<'s>,
    ) -> Result<Self, CrowdError> {
        let indices = cfg.index_len()?;
        let words = cfg.bitmap_words();
        let pages = cfg.page_count();
        Self::init(
            CrowdConfigRef::Borrowed(config),
            cfg,
            Storage {
                alive_bits: borrow(b.alive_bits, words)?,
                sleep_bits: borrow(b.sleep_bits, words)?,
                unit_pages: borrow(b.unit_pages, pages)?,
                group_orders: borrow(b.group_orders, cfg.max_group_orders)?,
                page_pool: borrow(b.page_pool, cfg.page_pool_slots)?,
                page_refs: borrow(b.page_refs, cfg.page_pool_slots)?,
                index_pool: borrow(b.index_pool, indices)?,
                index_refs: borrow(b.index_refs, cfg.index_pool_slots)?,
                membership_scratch: borrow(b.membership_scratch, cfg.max_units)?,
            },
        )
    }

    fn init(
        config: CrowdConfigRef<'s>,
        cfg: CrowdWorldConfig,
        mut b: Storage<'s>,
    ) -> Result<Self, CrowdError> {
        let instance_id = next_id()?;
        b.alive_bits.fill(0);
        b.sleep_bits.fill(0);
        for (i, h) in b.unit_pages.iter_mut().enumerate() {
            *h = i as u32;
        }
        Ok(Self {
            config,
            cfg,
            instance_id,
            pool_epoch: 0,
            plan_gen: 0,
            planned_tick: None,
            min_next_tick: Tick(0),
            pages: Pool::new(b.page_refs, cfg.page_count()),
            indices: Pool::new(b.index_refs, 1),
            current_index_handle: 0,
            live_count: 0,
            order_count: 0,
            digest: None,
            alive_bits: b.alive_bits,
            sleep_bits: b.sleep_bits,
            unit_pages: b.unit_pages,
            group_orders: b.group_orders,
            page_pool: b.page_pool,
            index_pool: b.index_pool,
            membership_scratch: b.membership_scratch,
        })
    }

    #[cfg(feature = "alloc")]
    fn allocate(config: CrowdConfigRef<'s>, cfg: CrowdWorldConfig) -> Result<Self, CrowdError> {
        let indices = cfg.index_len()?;
        let words = cfg.bitmap_words();
        let pages = cfg.page_count();
        Self::init(
            config,
            cfg,
            Storage {
                alive_bits: MutBuf::owned_filled(words, Default::default()),
                sleep_bits: MutBuf::owned_filled(words, Default::default()),
                unit_pages: MutBuf::owned_filled(pages, Default::default()),
                group_orders: MutBuf::owned_filled(cfg.max_group_orders, Default::default()),
                page_pool: MutBuf::owned_filled(cfg.page_pool_slots, Default::default()),
                page_refs: MutBuf::owned_filled(cfg.page_pool_slots, Default::default()),
                index_pool: MutBuf::owned_filled(indices, Default::default()),
                index_refs: MutBuf::owned_filled(cfg.index_pool_slots, Default::default()),
                membership_scratch: MutBuf::owned_filled(cfg.max_units, Default::default()),
            },
        )
    }

    /// Reserve world storage once, borrowing immutable tables.
    ///
    /// # Errors
    ///
    /// Returns [`CrowdError::InvalidConfig`] if `cfg` dimensions are invalid, or
    /// [`CrowdError::CapacityExceeded`] if index sizing overflows.
    #[cfg(feature = "alloc")]
    pub fn new_owned(
        config: &'s CompiledCrowdConfig<'s>,
        cfg: CrowdWorldConfig,
    ) -> Result<Self, CrowdError> {
        Self::allocate(CrowdConfigRef::Borrowed(config), cfg)
    }

    /// Storage limits for this world.
    pub fn config(&self) -> CrowdWorldConfig {
        self.cfg
    }

    /// Immutable bound action tables.
    pub fn compiled_config(&self) -> &CompiledCrowdConfig<'_> {
        &self.config
    }

    /// Number of live units, including sleepers.
    pub fn live_count(&self) -> usize {
        self.live_count
    }

    /// First legal tick for the next plan.
    pub fn min_next_tick(&self) -> Tick {
        self.min_next_tick
    }

    /// Remaining physical page headroom.
    pub fn free_pages(&self) -> usize {
        self.pages.free
    }

    /// Number of logical pages in a full plan.
    pub fn page_count(&self) -> usize {
        self.unit_pages.len()
    }

    fn bump_epoch(&mut self) {
        self.pool_epoch = self
            .pool_epoch
            .checked_add(1)
            .expect("pool epoch exhausted");
    }

    fn invalidate(&mut self) {
        self.bump_epoch();
        self.planned_tick = None;
        self.digest = None;
    }

    fn page(&self, p: usize) -> &CrowdPage {
        &self.page_pool[self.unit_pages[p] as usize]
    }

    fn shared(&self, p: usize) -> bool {
        self.pages.count(self.unit_pages[p]) > 1
    }
    // Call only after preflighting the complete write set.
    fn writable_page(&mut self, p: usize) -> &mut CrowdPage {
        let old = self.unit_pages[p];
        if self.shared(p) {
            let h = self.pages.take();
            self.page_pool[h as usize] = self.page_pool[old as usize].clone();
            self.pages.release(old);
            self.unit_pages[p] = h;
        }
        &mut self.page_pool[self.unit_pages[p] as usize]
    }

    fn slots(&self, h: u32, n: usize) -> &[u32] {
        let base = h as usize * self.cfg.max_units;
        &self.index_pool[base..base + n]
    }

    fn index_available(&self) -> Result<(), CrowdError> {
        if self.indices.count(self.current_index_handle) > 1 && self.indices.free == 0 {
            Err(CapacityExceeded)
        } else {
            Ok(())
        }
    }

    fn writable_index(&mut self, copy: bool) -> usize {
        let old = self.current_index_handle;
        let n = self.cfg.max_units;
        if self.indices.count(old) > 1 {
            let h = self.indices.take();
            if copy {
                let base = old as usize * n;
                self.index_pool
                    .copy_within(base..base + self.live_count, h as usize * n);
            }
            self.indices.release(old);
            self.current_index_handle = h;
        }
        self.current_index_handle as usize * n
    }

    fn find(&self, id: CrowdUnitId) -> Option<usize> {
        let slots = self.slots(self.current_index_handle, self.live_count);
        let i = slots.binary_search_by_key(&id, |&s| self.slot_id(s)).ok()?;
        Some(slots[i] as usize)
    }

    fn slot_id(&self, s: u32) -> CrowdUnitId {
        self.page(s as usize / PAGE).ids[s as usize % PAGE]
    }

    /// Look up the complete state of a live unit.
    pub fn unit_state(&self, id: CrowdUnitId) -> Option<CrowdUnitState> {
        let s = self.find(id)?;
        Some(self.page(s / PAGE).get(s % PAGE, bit(&self.sleep_bits, s)))
    }

    /// Insert a single idle, awake unit.
    pub fn spawn_unit(
        &mut self,
        id: CrowdUnitId,
        group: CrowdGroup,
        archetype: CrowdArchetypeId,
    ) -> Result<(), CrowdError> {
        self.spawn_units(&[(id, group, archetype)]).map(|_| ())
    }

    /// Validate the whole batch before assigning lowest free slots in input order.
    pub fn spawn_units(
        &mut self,
        units: &[(CrowdUnitId, CrowdGroup, CrowdArchetypeId)],
    ) -> Result<usize, CrowdError> {
        let n = units.len();
        if n == 0 {
            return Ok(0);
        }
        if n > self.cfg.max_units - self.live_count {
            return Err(CapacityExceeded);
        }
        for (i, &(id, _, a)) in units.iter().enumerate() {
            if self.config.archetype(a).is_none() || self.find(id).is_some() {
                return Err(InvalidInput);
            }
            self.membership_scratch[i] = i as u32;
        }
        let scratch = &mut self.membership_scratch[..n];
        scratch.sort_unstable_by_key(|&i| units[i as usize].0);
        if scratch
            .windows(2)
            .any(|w| units[w[0] as usize].0 == units[w[1] as usize].0)
        {
            return Err(InvalidInput);
        }
        self.index_available()?;
        let mut remaining = n;
        let mut needed = 0;
        for (p, words) in self.alive_bits.chunks(WORDS_PER_PAGE).enumerate() {
            let free = words
                .iter()
                .map(|w| w.count_zeros() as usize)
                .sum::<usize>();
            if free > 0 {
                needed += usize::from(self.shared(p));
                remaining = remaining.saturating_sub(free);
                if remaining == 0 {
                    break;
                }
            }
        }
        if needed > self.free_pages() {
            return Err(CapacityExceeded);
        }
        let base = self.writable_index(true);
        let mut word = 0;
        for (i, &(id, group, archetype)) in units.iter().enumerate() {
            while self.alive_bits[word] == u64::MAX {
                word += 1;
            }
            let slot = word * 64 + self.alive_bits[word].trailing_ones() as usize;
            self.writable_page(slot / PAGE).set(
                slot % PAGE,
                CrowdUnitState {
                    id,
                    group,
                    archetype,
                    ..Default::default()
                },
            );
            set_bit(&mut self.alive_bits, slot, true);
            self.index_pool[base + self.live_count + i] = slot as u32;
        }
        // Translate the sorted permutation into new slots, then merge backwards.
        for i in &mut self.membership_scratch[..n] {
            *i = self.index_pool[base + self.live_count + *i as usize];
        }
        let (mut old, mut new) = (self.live_count, n);
        while new != 0 {
            let s = self.membership_scratch[new - 1];
            let next = if old > 0 && self.slot_id(self.index_pool[base + old - 1]) > self.slot_id(s)
            {
                old -= 1;
                self.index_pool[base + old]
            } else {
                new -= 1;
                s
            };
            self.index_pool[base + old + new] = next;
        }
        self.live_count += n;
        self.invalidate();
        Ok(n)
    }

    /// Remove a known unit without writing its page.
    pub fn despawn_unit(&mut self, id: CrowdUnitId) -> Result<(), CrowdError> {
        self.despawn_units(&[id]).map(|_| ())
    }

    /// Mark unique live slots in scratch, then compact the canonical index once.
    pub fn despawn_units(&mut self, ids: &[CrowdUnitId]) -> Result<usize, CrowdError> {
        if ids.is_empty() {
            return Ok(0);
        }
        let words = self.cfg.max_units.div_ceil(32);
        self.membership_scratch[..words].fill(0);
        for &id in ids {
            let s = self.find(id).ok_or(InvalidInput)?;
            let mark = &mut self.membership_scratch[s / 32];
            let mask = 1 << (s % 32);
            if *mark & mask != 0 {
                return Err(InvalidInput);
            }
            *mark |= mask;
        }
        self.index_available()?;
        // A shared source stays retained by its snapshots. Stream survivors
        // directly into the new version, or compact in place when exclusive.
        let source = self.current_index_handle as usize * self.cfg.max_units;
        let base = self.writable_index(false);
        let mut kept = 0;
        for i in 0..self.live_count {
            let s = self.index_pool[source + i] as usize;
            if self.membership_scratch[s / 32] & (1 << (s % 32)) != 0 {
                set_bit(&mut self.alive_bits, s, false);
                set_bit(&mut self.sleep_bits, s, false);
            } else {
                self.index_pool[base + kept] = s as u32;
                kept += 1;
            }
        }
        self.live_count = kept;
        self.invalidate();
        Ok(ids.len())
    }

    /// Update only the sleeping bitmap.
    pub fn set_unit_sleep(&mut self, id: CrowdUnitId, sleeping: bool) -> Result<(), CrowdError> {
        let s = self.find(id).ok_or(InvalidInput)?;
        if bit(&self.sleep_bits, s) != sleeping {
            set_bit(&mut self.sleep_bits, s, sleeping);
            self.invalidate();
        }
        Ok(())
    }

    /// Reassign a commander, copying at most one shared page.
    pub fn set_unit_group(&mut self, id: CrowdUnitId, group: CrowdGroup) -> Result<(), CrowdError> {
        let s = self.find(id).ok_or(InvalidInput)?;
        let p = s / PAGE;
        if self.page(p).groups[s % PAGE] != group {
            if self.shared(p) && self.free_pages() == 0 {
                return Err(CapacityExceeded);
            }
            self.writable_page(p).groups[s % PAGE] = group;
            self.invalidate();
        }
        Ok(())
    }

    fn order_position(&self, id: AgentId) -> Result<usize, usize> {
        self.group_orders[..self.order_count].binary_search_by_key(&id, |o| o.0)
    }

    fn valid_order(&self, order: CrowdGroupOrder) -> bool {
        order.utility > UtilityValue::ZERO && self.config.action(order.action).is_some()
    }

    /// Insert or replace a committed commander order before planning the next frame.
    pub fn set_group_order(
        &mut self,
        regiment: AgentId,
        order: CrowdGroupOrder,
    ) -> Result<(), CrowdError> {
        if !self.valid_order(order) {
            return Err(InvalidInput);
        }
        let i = match self.order_position(regiment) {
            Ok(i) => i,
            Err(i) => {
                if self.order_count == self.group_orders.len() {
                    return Err(CapacityExceeded);
                }
                self.group_orders.copy_within(i..self.order_count, i + 1);
                self.order_count += 1;
                i
            }
        };
        self.group_orders[i] = (regiment, order);
        self.invalidate();
        Ok(())
    }

    /// Clear a projected order, returning whether it existed.
    pub fn clear_group_order(&mut self, regiment: AgentId) -> bool {
        let Ok(i) = self.order_position(regiment) else {
            return false;
        };
        self.group_orders.copy_within(i + 1..self.order_count, i);
        self.order_count -= 1;
        self.invalidate();
        true
    }

    /// Look up the current projected order in logarithmic time.
    pub fn group_order(&self, regiment: AgentId) -> Option<CrowdGroupOrder> {
        self.order_position(regiment)
            .ok()
            .map(|i| self.group_orders[i].1)
    }

    /// Borrow all active projected regiment orders in ascending commander `AgentId` order.
    pub fn group_orders(&self) -> &[(AgentId, CrowdGroupOrder)] {
        &self.group_orders[..self.order_count]
    }
}

#[cfg(feature = "alloc")]
impl CrowdWorld<'static> {
    /// Reserve a self-contained world sharing owned tables.
    pub fn new_shared(
        config: alloc::sync::Arc<CompiledCrowdConfig<'static>>,
        cfg: CrowdWorldConfig,
    ) -> Result<Self, CrowdError> {
        Self::allocate(CrowdConfigRef::Shared(config), cfg)
    }
}

impl CrowdWorld<'_> {
    /// Iterate live units in ascending stable identity order.
    pub fn units_by_id(&self) -> impl ExactSizeIterator<Item = CrowdUnitState> + '_ {
        self.slots(self.current_index_handle, self.live_count)
            .iter()
            .map(|&s| {
                let s = s as usize;
                self.page(s / PAGE).get(s % PAGE, bit(&self.sleep_bits, s))
            })
    }

    fn valid_unit(&self, u: CrowdUnitState) -> bool {
        self.config.archetype(u.archetype).is_some()
            && match u.active_action {
                Some(id) => self.config.action(id).is_some(),
                None => u.commit_until == Tick(0),
            }
    }
}

#[cfg(all(test, feature = "alloc"))]
mod tests;
