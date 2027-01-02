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

/// Local action scales for a single group, indexed by global action ID.
#[derive(Debug, Clone, Copy)]
pub struct CrowdGroupWeightRow<'a> {
    /// Group to override.
    pub group: CrowdGroup,
    /// Nonnegative scales in compiled action order.
    pub scales: &'a [UtilityValue],
}
/// Borrowed per-tick weight overrides, independent of snapshot state.
#[derive(Debug, Clone, Copy)]
pub struct CrowdGroupWeightOverlay<'a> {
    config_hash: [u8; 32],
    content_hash: [u8; 32],
    rows: &'a [CrowdGroupWeightRow<'a>],
}
impl<'a> CrowdGroupWeightOverlay<'a> {
    /// Validate strictly increasing groups and one scale per compiled action.
    pub fn new(
        config: &CompiledCrowdConfig<'_>,
        rows: &'a [CrowdGroupWeightRow<'a>],
    ) -> Result<Self, CrowdError> {
        if !rows.is_sorted_by(|a, b| a.group < b.group) {
            return Err(InvalidInput);
        }
        let config_hash = config.config_hash();
        let mut h = krisix::snapshot::CanonicalHasher::new(b"crowd.group.weights.v1");
        h.update(&config_hash);
        h.update(&(rows.len() as u64).to_le_bytes());
        for row in rows {
            if row.scales.len() != config.actions().len() {
                return Err(InvalidInput);
            }
            match row.group {
                CrowdGroup::Independent => h.update(&[0]),
                CrowdGroup::Regiment(id) => {
                    h.update(&[1]);
                    h.update(&id.0.to_le_bytes());
                }
            }
            for v in row.scales {
                h.update(&v.to_bits().to_le_bytes());
            }
        }
        Ok(Self {
            config_hash,
            content_hash: h.finalize(),
            rows,
        })
    }
    /// Canonical identity including the compiled configuration.
    pub fn content_hash(&self) -> [u8; 32] {
        self.content_hash
    }
    fn scales(&self, group: CrowdGroup) -> Option<&'a [UtilityValue]> {
        self.rows
            .binary_search_by_key(&group, |r| r.group)
            .ok()
            .map(|i| self.rows[i].scales)
    }
    fn validate(&self, config: &CompiledCrowdConfig<'_>) -> Result<[u8; 32], CrowdError> {
        if self.config_hash != config.config_hash() {
            return Err(InvalidInput);
        }
        Ok(self.content_hash)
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

/// Number of live units sharing a group and action, including sleepers.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrowdActionCount {
    /// Commander link.
    pub group: CrowdGroup,
    /// Active action or idle.
    pub action: Option<CrowdActionId>,
    /// Units in this bucket.
    pub count: u32,
}

/// Group membership for next-frame commander feedback.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CrowdGroupSummary {
    /// Commander link.
    pub group: CrowdGroup,
    /// All surviving units.
    pub live_count: u32,
    /// Surviving units with the sleep bit clear, regardless of cadence.
    pub awake_count: u32,
}

/// Evaluation schedule shared by every archetype in a group.
/// A group is due when `(tick.0 % u64::from(cadence.period)) == u64::from(cadence.phase)`,
/// matching [`krisix::scheduler::phase_matches`] even at `u64::MAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CrowdGroupCadence {
    /// Positive evaluation period in ticks.
    pub period: u32,
    /// Tick remainder strictly below the period.
    pub phase: u32,
}

impl Default for CrowdGroupCadence {
    fn default() -> Self {
        Self {
            period: 1,
            phase: 0,
        }
    }
}

impl CrowdGroupCadence {
    fn canonical(self) -> bool {
        self.period > 1 && self.phase < self.period
    }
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
    /// Maximum simultaneous orders. Cadences have a separate table of at least one entry.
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

    /// Number of non-default group schedules that fit in this world.
    pub fn cadence_capacity(self) -> usize {
        self.max_group_orders.max(1)
    }

    /// Required length of the shared membership and order permutation scratch.
    pub fn scratch_len(self) -> usize {
        self.max_units.max(self.max_group_orders)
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
        core::alloc::Layout::array::<(CrowdGroup, CrowdGroupCadence)>(self.cadence_capacity())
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
    /// Sorted overrides, sized by [CrowdWorldConfig::cadence_capacity].
    pub group_cadences: &'s mut [(CrowdGroup, CrowdGroupCadence)],
    /// Physical pages.
    pub page_pool: &'s mut [CrowdPage],
    /// Page counts and free list.
    pub page_refs: &'s mut [u32],
    /// Versioned ID index storage.
    pub index_pool: &'s mut [u32],
    /// Index counts and free list.
    pub index_refs: &'s mut [u32],
    /// Permutations and casualty marks, sized by [CrowdWorldConfig::scratch_len].
    pub membership_scratch: &'s mut [u32],
}

#[derive(Debug)]
struct Storage<'s> {
    alive_bits: MutBuf<'s, u64>,
    sleep_bits: MutBuf<'s, u64>,
    unit_pages: MutBuf<'s, u32>,
    group_orders: MutBuf<'s, (AgentId, CrowdGroupOrder)>,
    group_cadences: MutBuf<'s, (CrowdGroup, CrowdGroupCadence)>,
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
    cadence_count: usize,
    digest: Option<[u8; 32]>,
    alive_bits: MutBuf<'s, u64>,
    sleep_bits: MutBuf<'s, u64>,
    unit_pages: MutBuf<'s, u32>,
    group_orders: MutBuf<'s, (AgentId, CrowdGroupOrder)>,
    group_cadences: MutBuf<'s, (CrowdGroup, CrowdGroupCadence)>,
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
                group_cadences: borrow(b.group_cadences, cfg.cadence_capacity())?,
                page_pool: borrow(b.page_pool, cfg.page_pool_slots)?,
                page_refs: borrow(b.page_refs, cfg.page_pool_slots)?,
                index_pool: borrow(b.index_pool, indices)?,
                index_refs: borrow(b.index_refs, cfg.index_pool_slots)?,
                membership_scratch: borrow(b.membership_scratch, cfg.scratch_len())?,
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
            cadence_count: 0,
            digest: None,
            alive_bits: b.alive_bits,
            sleep_bits: b.sleep_bits,
            unit_pages: b.unit_pages,
            group_orders: b.group_orders,
            group_cadences: b.group_cadences,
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
                group_cadences: MutBuf::owned_filled(cfg.cadence_capacity(), Default::default()),
                page_pool: MutBuf::owned_filled(cfg.page_pool_slots, Default::default()),
                page_refs: MutBuf::owned_filled(cfg.page_pool_slots, Default::default()),
                index_pool: MutBuf::owned_filled(indices, Default::default()),
                index_refs: MutBuf::owned_filled(cfg.index_pool_slots, Default::default()),
                membership_scratch: MutBuf::owned_filled(cfg.scratch_len(), Default::default()),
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
        if self.mark_units(ids, true)? == 0 {
            return Ok(0);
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

    /// Set sleep bits atomically. Repeated IDs are harmless.
    pub fn set_units_sleep(
        &mut self,
        ids: &[CrowdUnitId],
        sleeping: bool,
    ) -> Result<(), CrowdError> {
        let words = self.mark_units(ids, false)?;
        let mut changed = false;
        for i in 0..words {
            let mask = u64::from(self.membership_scratch[i]) << (32 * (i % 2));
            let bits = &mut self.sleep_bits[i / 2];
            let next = if sleeping {
                *bits | mask
            } else {
                *bits & !mask
            };
            changed |= *bits != next;
            *bits = next;
        }
        if changed {
            self.invalidate();
        }
        Ok(())
    }

    /// Toggle matching live units in one scan, returning the number of changed bits.
    pub fn set_group_sleep(&mut self, group: CrowdGroup, sleeping: bool) -> usize {
        let mut toggled = 0;
        for (i, &alive) in self.alive_bits.iter().enumerate() {
            let bits = &mut self.sleep_bits[i];
            let mut candidates = alive & if sleeping { !*bits } else { *bits };
            let page = &self.page_pool[self.unit_pages[i / WORDS_PER_PAGE] as usize];
            while candidates != 0 {
                let lane = candidates.trailing_zeros() as usize;
                if page.groups[i % WORDS_PER_PAGE * 64 + lane] == group {
                    *bits ^= 1 << lane;
                    toggled += 1;
                }
                candidates &= candidates - 1;
            }
        }
        if toggled != 0 {
            self.invalidate();
        }
        toggled
    }

    // Validate before mutation and deduplicate in slot order. Only despawn requires unique IDs.
    fn mark_units(
        &mut self,
        ids: &[CrowdUnitId],
        require_unique: bool,
    ) -> Result<usize, CrowdError> {
        if ids.is_empty() {
            return Ok(0);
        }
        let words = self.cfg.max_units.div_ceil(32);
        self.membership_scratch[..words].fill(0);
        for &id in ids {
            let s = self.find(id).ok_or(InvalidInput)?;
            let mark = &mut self.membership_scratch[s / 32];
            let mask = 1 << (s % 32);
            if require_unique && *mark & mask != 0 {
                return Err(InvalidInput);
            }
            *mark |= mask;
        }
        Ok(words)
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

    /// Reassign live units atomically, charging each changed shared page once.
    pub fn set_units_group(
        &mut self,
        ids: &[CrowdUnitId],
        group: CrowdGroup,
    ) -> Result<(), CrowdError> {
        let words = self.mark_units(ids, false)?;
        let mut needed = 0;
        let mut last = None;
        // Prune unchanged slots before counting pages. Marks are in physical order.
        for i in 0..words {
            let mut marks = self.membership_scratch[i];
            while marks != 0 {
                let lane = marks.trailing_zeros() as usize;
                let s = i * 32 + lane;
                let p = s / PAGE;
                if self.page(p).groups[s % PAGE] == group {
                    self.membership_scratch[i] &= !(1 << lane);
                } else if last != Some(p) {
                    needed += usize::from(self.shared(p));
                    last = Some(p);
                }
                marks &= marks - 1;
            }
        }
        if needed > self.free_pages() {
            return Err(CapacityExceeded);
        }
        if last.is_some() {
            for i in 0..words {
                let mut marks = self.membership_scratch[i];
                while marks != 0 {
                    let s = i * 32 + marks.trailing_zeros() as usize;
                    self.writable_page(s / PAGE).groups[s % PAGE] = group;
                    marks &= marks - 1;
                }
            }
            self.invalidate();
        }
        Ok(())
    }

    /// Change local actions while preserving cooldown. An ineligible incumbent loses its lock.
    pub fn set_unit_archetype(
        &mut self,
        id: CrowdUnitId,
        archetype: CrowdArchetypeId,
    ) -> Result<(), CrowdError> {
        let def = self.config.archetype(archetype).ok_or(InvalidInput)?;
        let s = self.find(id).ok_or(InvalidInput)?;
        let (p, i) = (s / PAGE, s % PAGE);
        if self.page(p).archetypes[i] == archetype {
            return Ok(());
        }
        if self.shared(p) && self.free_pages() == 0 {
            return Err(CapacityExceeded);
        }
        let actions = def
            .actions
            .slice(self.config.as_spec().archetype_actions)
            .expect("validated compiled crowd config");
        let reset = self.page(p).active_actions[i].is_some_and(|a| !actions.contains(&a));
        let page = self.writable_page(p);
        page.archetypes[i] = archetype;
        if reset {
            page.active_actions[i] = None;
            page.commit_until[i] = Tick(0);
        }
        self.invalidate();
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

    /// Atomically upsert orders in any order. Duplicate commander IDs are invalid.
    pub fn set_group_orders(
        &mut self,
        orders: &[(AgentId, CrowdGroupOrder)],
    ) -> Result<(), CrowdError> {
        if orders.is_empty() {
            return Ok(());
        }
        if orders.len() > self.group_orders.len() {
            return Err(CapacityExceeded);
        }
        let mut total = self.order_count;
        for (i, &(id, order)) in orders.iter().enumerate() {
            if !self.valid_order(order) {
                return Err(InvalidInput);
            }
            total += usize::from(self.order_position(id).is_err());
            self.membership_scratch[i] = i as u32;
        }
        let permutation = &mut self.membership_scratch[..orders.len()];
        let key = |&i: &u32| orders[i as usize].0;
        permutation.sort_unstable_by_key(key);
        if permutation
            .windows(2)
            .any(|pair| key(&pair[0]) == key(&pair[1]))
        {
            return Err(InvalidInput);
        }
        if total > self.group_orders.len() {
            return Err(CapacityExceeded);
        }
        // Merge backwards so unread entries survive replacements at full capacity.
        let mut old = self.order_count;
        let mut dst = total;
        for &i in permutation.iter().rev() {
            let next = orders[i as usize];
            while old > 0 && self.group_orders[old - 1].0 > next.0 {
                old -= 1;
                dst -= 1;
                self.group_orders[dst] = self.group_orders[old];
            }
            if old > 0 && self.group_orders[old - 1].0 == next.0 {
                old -= 1;
            }
            dst -= 1;
            self.group_orders[dst] = next;
        }
        self.order_count = total;
        self.invalidate();
        Ok(())
    }

    /// Remove every commander order while keeping all group schedules.
    pub fn clear_all_group_orders(&mut self) {
        if self.order_count != 0 {
            self.order_count = 0;
            self.invalidate();
        }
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

    /// Non-default schedules in ascending group order.
    pub fn group_cadences(&self) -> &[(CrowdGroup, CrowdGroupCadence)] {
        &self.group_cadences[..self.cadence_count]
    }

    fn cadence_position(&self, group: CrowdGroup) -> Result<usize, usize> {
        self.group_cadences()
            .binary_search_by_key(&group, |entry| entry.0)
    }

    fn group_due(&self, group: CrowdGroup, tick: Tick) -> bool {
        let Ok(i) = self.cadence_position(group) else {
            return true;
        };
        let cadence = self.group_cadences[i].1;
        (tick.0 % u64::from(cadence.period)) == u64::from(cadence.phase)
    }

    /// Set a positive period and phase below the period. A period of one removes the override.
    pub fn set_group_cadence(
        &mut self,
        group: CrowdGroup,
        cadence: CrowdGroupCadence,
    ) -> Result<(), CrowdError> {
        if cadence == CrowdGroupCadence::default() {
            self.clear_group_cadence(group);
            return Ok(());
        }
        if !cadence.canonical() {
            return Err(InvalidInput);
        }
        let i = match self.cadence_position(group) {
            Ok(i) if self.group_cadences[i].1 == cadence => return Ok(()),
            Ok(i) => i,
            Err(i) => {
                if self.cadence_count == self.group_cadences.len() {
                    return Err(CapacityExceeded);
                }
                self.group_cadences
                    .copy_within(i..self.cadence_count, i + 1);
                self.cadence_count += 1;
                i
            }
        };
        self.group_cadences[i] = (group, cadence);
        self.invalidate();
        Ok(())
    }

    /// Restore evaluation on every tick.
    pub fn clear_group_cadence(&mut self, group: CrowdGroup) {
        if let Ok(i) = self.cadence_position(group) {
            self.group_cadences
                .copy_within(i + 1..self.cadence_count, i);
            self.cadence_count -= 1;
            self.invalidate();
        }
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

    /// Count all live units by ascending group and then action (idle first).
    /// Returns the written prefix length. Insufficient capacity clears the partial result.
    pub fn action_counts_into(&self, out: &mut [CrowdActionCount]) -> Result<usize, CrowdError> {
        self.histogram(
            out,
            |u| (u.group, u.active_action),
            |row| (row.group, row.action),
            |row, u| {
                row.group = u.group;
                row.action = u.active_action;
                row.count += 1;
            },
        )
    }

    /// Report live and awake counts by ascending group, including groups with no awake units.
    /// Returns the written prefix length. Insufficient capacity clears the partial result.
    pub fn group_summaries_into(&self, out: &mut [CrowdGroupSummary]) -> Result<usize, CrowdError> {
        self.histogram(
            out,
            |u| u.group,
            |row| row.group,
            |row, u| {
                row.group = u.group;
                row.live_count += 1;
                row.awake_count += u32::from(!u.sleeping);
            },
        )
    }

    fn histogram<T: Copy + Default, K: Ord>(
        &self,
        out: &mut [T],
        unit_key: impl Fn(CrowdUnitState) -> K,
        row_key: impl Fn(&T) -> K,
        add: impl Fn(&mut T, CrowdUnitState),
    ) -> Result<usize, CrowdError> {
        let mut len = 0;
        for unit in self.units_by_id() {
            let i = match out[..len].binary_search_by_key(&unit_key(unit), &row_key) {
                Ok(i) => i,
                Err(i) => {
                    if len == out.len() {
                        out.fill(T::default());
                        return Err(CapacityExceeded);
                    }
                    out.copy_within(i..len, i + 1);
                    out[i] = T::default();
                    len += 1;
                    i
                }
            };
            add(&mut out[i], unit);
        }
        Ok(len)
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
