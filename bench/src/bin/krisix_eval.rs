//! Paired side-swapped 2-AP squad evaluation (ADR-0013 §6).
#![forbid(unsafe_code)]
use krisix::{
    brain::{ConsiderationDef, IndexRange, OwnedBrainSpec, QuotaPoolDef, ScopeDef},
    prelude::*,
};
use krisix_search::prelude::*;
use krisix_spatial::prelude::*;
use std::{cmp::Ordering, fmt::Write, num::NonZeroU16, path::PathBuf, time::Instant};

type Result<T, E = Box<dyn std::error::Error>> = std::result::Result<T, E>;
type Move = (ActionId, TargetKey);
const RIFLE: ActionId = ActionId(0);
const OIL: ActionId = ActionId(1);
const FIRE: ActionId = ActionId(2);
const COUNTER: ActionId = ActionId(3);
const PATCH: ActionId = ActionId(4);
const HP: u8 = 26;
const LAST_TURN: u8 = 24;
const COVER: u8 = 0;
const FUEL: u8 = 1;
const HEAT: u8 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    Lookahead,
    Greedy,
}
impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Lookahead => "lookahead_tt",
            Self::Greedy => "greedy_1step",
        }
    }
    fn parse(s: &str) -> Result<Self> {
        match s {
            "lookahead_tt" => Ok(Self::Lookahead),
            "greedy_1step" => Ok(Self::Greedy),
            _ => Err(format!("unknown policy {s}").into()),
        }
    }
}
const DEFAULT_POLICIES: [Policy; 2] = [Policy::Lookahead, Policy::Greedy];
struct Options {
    pairs: u32,
    seed: u64,
    policies: [Policy; 2],
    replay: Option<(u64, usize)>,
    output: Option<PathBuf>,
}
fn seed_value(s: &str) -> Result<u64> {
    let s = s.replace('_', "");
    Ok(match s.strip_prefix("0x") {
        Some(hex) => u64::from_str_radix(hex, 16)?,
        None => s.parse()?,
    })
}
fn parse(mut args: impl Iterator<Item = String>) -> Result<Options> {
    let mut opts = Options {
        pairs: 500,
        seed: 0x5EED_0300,
        policies: DEFAULT_POLICIES,
        replay: None,
        output: None,
    };
    let (mut replay, mut leg) = (None, None);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--quick" => opts.pairs = 25,
            "--pairs" => opts.pairs = value()?.parse()?,
            "--seed" => opts.seed = seed_value(&value()?)?,
            "--policy-a" => opts.policies[0] = Policy::parse(&value()?)?,
            "--policy-b" => opts.policies[1] = Policy::parse(&value()?)?,
            "--replay" => replay = Some(seed_value(&value()?)?),
            "--leg" => leg = Some(value()?.parse::<usize>()?),
            "--json-out" => opts.output = Some(value()?.into()),
            _ => return Err(format!("unknown argument {flag}").into()),
        }
    }
    opts.replay = match (replay, leg) {
        (None, None) => None,
        (Some(seed), Some(leg @ 0..=1)) => Some((seed, leg)),
        _ => return Err("use --replay <pair_seed> with --leg <0|1>".into()),
    };
    if opts.pairs == 0 {
        return Err("--pairs must be positive".into());
    }
    Ok(opts)
}

// Mirrored squadmates share a logical slot and round. Skipping a draw never
// shifts the other unit's stream or even the same unit's next AP.
#[repr(u8)]
enum Event {
    InitialOil,
    FireHit,
    Explain,
}
fn event_key(seed: u64, actor: usize, turn: u8, kind: Event, ordinal: u8) -> [u8; 12] {
    let slot = (actor % 2) as u8;
    let round = turn.div_ceil(2);
    let mut key = [0; 12];
    key[..8].copy_from_slice(&seed.to_le_bytes());
    key[8..].copy_from_slice(&[slot, round, kind as u8, ordinal]);
    key
}
fn draw(seed: u64, actor: usize, turn: u8, kind: Event, ordinal: u8) -> u8 {
    blake3::hash(&event_key(seed, actor, turn, kind, ordinal)).as_bytes()[0]
}
fn brain() -> Result<CompiledBrain<'static>> {
    let ids = [RIFLE, OIL, FIRE];
    let leases = QuotaBindings::from_pair(PoolId(0), PoolId(1))?;
    let actions = ids.map(|id| ActionDef {
        id,
        channel: ChannelId(0),
        priority: 1,
        resources: ResourceMask(1),
        targeted: true,
        aggregation: Aggregation::Product,
        weight: UtilityValue::ONE,
        hysteresis_multiplier: UtilityValue::ONE,
        hysteresis_additive: UtilityValue::ZERO,
        considerations: IndexRange::new(u32::from(id.0) * 2, 2),
        min_commit_ticks: TickDelta(0),
        cooldown_group: None,
        cooldown_ticks: TickDelta(0),
        max_duration_ticks: None,
        quota_bindings: leases,
        quota_lease_ticks: TickDelta(2),
        delivery: ActionDeliveryPolicy::Continuous,
    });
    let axes = (0..6)
        .map(|key| ConsiderationDef {
            source: InputSource::TargetPaired(InputKey(key)),
            domain_min: NormalizedScore::ZERO,
            domain_max: NormalizedScore::ONE,
            curve: ResponseCurve::identity(),
        })
        .collect();
    Ok(CompiledBrain::bind_owned(OwnedBrainSpec {
        num_channels: 1,
        root_scope: ScopeId(0),
        default_cadence_period: 1,
        scopes: Box::new([ScopeDef {
            id: ScopeId(0),
            parent: None,
            depth: 0,
            actions: IndexRange::new(0, 3),
            transitions: IndexRange::new(0, 0),
            unhandled_completion: UnhandledCompletionPolicy::Stay,
            failure_target: None,
        }]),
        scope_actions: Box::new(ids),
        actions: Box::new(actions),
        considerations: axes,
        lut_table: Box::default(),
        transitions: Box::default(),
        slot_writes: Box::default(),
        transient_slots: Box::default(),
        group_slots: Box::default(),
        persistent_slots: Box::default(),
        num_cooldown_groups: 0,
        quota_pools: Box::new([
            QuotaPoolDef {
                id: PoolId(0),
                capacity: 1,
                keying: QuotaKeying::ByVantageCell,
            },
            QuotaPoolDef {
                id: PoolId(1),
                capacity: 1,
                keying: QuotaKeying::ByTarget,
            },
        ]),
    })?)
}
// Two sheltered firing bays connected to one shared raised deck per squad.
fn bay(side: usize, station: usize) -> CellKey {
    CellKey {
        chunk_x: 0,
        chunk_y: 0,
        local_x: if side == 0 { 1 } else { 6 },
        local_y: [2, 4, 3][station],
        floor: u16::from(station == 2),
    }
}
#[derive(Clone, Copy)]
struct Unit {
    hp: u8,
    at: CellKey,
}
struct Board {
    units: [Unit; 4],
    grid: ChunkedGridField<'static>,
    flow: FlowField<'static>,
    scratch: ReachableScratch<'static>,
}
impl Board {
    fn new(seed: u64) -> Result<Self> {
        let mut cfg = GridConfig {
            chunks_x: 1,
            chunks_y: 1,
            chunk_size: 8,
            floors: 2,
            layers: 3,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            diffusion: 0.,
            decay: 0.,
            layer_params: [None; MAX_LAYERS],
            max_portals: 0,
            update_policy: UpdatePolicy::EveryTick,
            layout_skew: FieldLayoutSkew(0),
            tile_pool_pages: 0,
        }
        .with_layer_diffusion(HEAT, 0., 0.5);
        cfg.tile_pool_pages = cfg.min_tile_pool_pages()?;
        let mut grid = ChunkedGridField::new_owned(cfg)?;
        let mut fc = FlowConfig {
            chunks_x: 1,
            chunks_y: 1,
            chunk_size: 8,
            floors: 2,
            origin_chunk_x: 0,
            origin_chunk_y: 0,
            max_goals: 1,
            max_portals: 4,
            layout_skew: FieldLayoutSkew(0),
            tile_pool_pages: 0,
        };
        fc.tile_pool_pages = fc.min_tile_pool_pages()?;
        let mut flow = FlowField::new_owned(fc)?;
        for side in 0..2 {
            let deck = bay(side, 2);
            let stairs = CellKey { floor: 0, ..deck };
            for (from, to) in [(stairs, deck), (deck, stairs)] {
                flow.add_portal(FlowPortal {
                    from,
                    to,
                    cost: NonZeroU16::new(10).unwrap(),
                })?;
            }
            for slot in 0..2 {
                let c = bay(side, slot);
                grid.set_cell(COVER, c, UtilityValue::ONE)?;
                if draw(seed, 2 * side + slot, 0, Event::InitialOil, 0) < 64 {
                    grid.set_cell(FUEL, c, UtilityValue::ONE)?;
                }
            }
        }
        let units = std::array::from_fn(|i| Unit {
            hp: HP,
            at: bay(i / 2, i % 2),
        });
        Ok(Self {
            units,
            grid,
            scratch: flow.alloc_reachable_scratch(),
            flow,
        })
    }
    fn sample(&self, layer: u8, cell: CellKey) -> f32 {
        self.grid.sample(layer, cell).unwrap().value.get()
    }
    fn digest(&self, turn: u8) -> blake3::Hash {
        let mut h = blake3::Hasher::new();
        h.update(&[turn]);
        for u in self.units {
            h.update(&[
                u.hp,
                u.at.local_x as u8,
                u.at.local_y as u8,
                u.at.floor as u8,
            ]);
        }
        h.update(&self.grid.canonical_digest());
        h.finalize()
    }
    fn health(&self, side: usize) -> u8 {
        self.units[2 * side].hp + self.units[2 * side + 1].hp
    }
    fn targets(&mut self, actor: usize, kernel: &Kernel<'_, '_>) -> Result<Vec<Candidate>> {
        let mut cells = [ReachableCell::default(); 32];
        let reachable = self.flow.reachable_from_into(
            self.units[actor].at,
            20,
            &mut self.scratch,
            &mut cells,
        )?;
        assert!(!reachable.truncated);
        let mut choices = Vec::with_capacity(4);
        let side = actor / 2;
        for from in [bay(side, actor % 2), bay(side, 2)] {
            let ally = self.units[actor ^ 1];
            if (ally.hp > 0 && ally.at == from)
                || !cells[..reachable.written].iter().any(|r| r.cell == from)
            {
                continue;
            }
            for (enemy, unit) in self.units.iter().enumerate().skip((1 - side) * 2).take(2) {
                let target = TargetKey::positioned(from, enemy as u64);
                if unit.hp > 0
                    && !kernel.active_leases().any(|l| {
                        l.key.target == target.quota_subject()
                            || l.key.target == TargetKey::Cell(from)
                    })
                {
                    choices.push(Candidate { target });
                }
            }
        }
        Ok(choices)
    }
}

// The first AP locks the firing position and opponent for the whole exchange.
// All unchanging world inputs live in Encounter, so the complete mutable state
// below is sufficient for equality in the per-search transposition table.
#[derive(Default, Copy, Clone, PartialEq, Eq)]
struct Duel {
    target: TargetKey,
    ap: u8,
    hp: u8,
    enemy: u8,
    oil: bool,
    ignited: bool,
}
impl Duel {
    fn key(&self) -> Option<(Self, u64)> {
        let c = self.target.cell()?;
        let hash = u64::from(self.hp) * 17
            + u64::from(self.enemy) * 31
            + u64::from(self.oil) * 7
            + u64::from(self.ignited) * 13
            + u64::from(c.floor) * 5
            + self.target.entity()?;
        Some((*self, hash))
    }
    fn value(self) -> SearchScore {
        // Compare damage in tenths of HP and reward removing a future activation.
        SearchScore(
            10 * (i64::from(self.hp) - i64::from(self.enemy))
                + 60 * (i64::from(self.enemy == 0) - i64::from(self.hp == 0)),
        )
    }
    fn reply(self, action: ActionId) -> Self {
        let mut next = self;
        match action {
            COUNTER => {
                next.hp = self
                    .hp
                    .saturating_sub(if self.target.cell().unwrap().floor == 1 {
                        4
                    } else {
                        1
                    })
            }
            PATCH => next.enemy = (self.enemy + 2).min(HP),
            _ => unreachable!(),
        }
        next
    }
}
struct Encounter<'a> {
    brain: &'a CompiledBrain<'a>,
    board: &'a Board,
    actor: AgentId,
    choices: &'a [Candidate],
}
impl Encounter<'_> {
    fn lock(&self, s: Duel, target: TargetKey) -> Duel {
        if s.ap < 2 {
            return s;
        }
        let enemy = self.board.units[target.entity().unwrap() as usize];
        let heat = self.board.sample(HEAT, target.cell().unwrap());
        Duel {
            target,
            enemy: enemy.hp,
            oil: self.board.sample(FUEL, enemy.at) > 0.,
            hp: s.hp.saturating_sub(heat as u8),
            ..s
        }
    }
    fn damage(&self, s: Duel, action: ActionId) -> u8 {
        let at = self.board.units[s.target.entity().unwrap() as usize].at;
        let cover = self.board.sample(COVER, at) as u8;
        let high = s.target.cell().unwrap().floor as u8;
        match action {
            RIFLE => 4 + high - cover,
            FIRE => 5 + 2 * high + 9 * u8::from(s.oil) - cover,
            _ => 0,
        }
    }
    fn resolve(&self, s: Duel, (action, target): Move, hit: bool) -> (Duel, StepKind) {
        let mut next = self.lock(s, target);
        next.ap -= 1;
        if next.hp > 0 && hit {
            next.enemy = next.enemy.saturating_sub(self.damage(next, action));
            if action == OIL {
                next.oil = true;
            }
            if action == FIRE && next.oil {
                next.ignited = true;
                next.oil = false;
            }
        }
        let kind = if next.enemy == 0 || next.hp == 0 {
            StepKind::Terminal
        } else if next.ap > 0 {
            StepKind::ContinueActor
        } else {
            StepKind::OpponentReply
        };
        (next, kind)
    }
    fn seed(&self, s: Duel, out: &mut [RankedAction<Move>]) -> Result<usize, SearchError> {
        seed_actions_from_iaus_into(
            self.brain,
            ScopeId(0),
            ChannelId(0),
            self.actor,
            &View {
                model: self,
                state: s,
                proposal: None,
            },
            SimdMode::Scalar4,
            ScoringMode::Exhaustive,
            &mut [TargetKey::None; 16],
            None,
            None,
            &mut [ScoredCandidate::default(); 12],
            10000,
            &[],
            out,
        )
    }
}
struct View<'a> {
    model: &'a Encounter<'a>,
    state: Duel,
    proposal: Option<Move>,
}
impl WorldView for View<'_> {
    fn gather_candidates(&self, _: AgentId, action: ActionId) -> CandidateBatch<'_> {
        let choices = self.model.choices;
        let target = if let Some((id, t)) = self.proposal {
            if action != id {
                return CandidateBatch(&[]);
            }
            t
        } else if self.state.ap == 2 {
            return CandidateBatch(choices);
        } else {
            self.state.target
        };
        CandidateBatch(
            choices
                .iter()
                .find(|c| c.target == target)
                .map_or(&[], std::slice::from_ref),
        )
    }
    fn read_input(
        &self,
        _: AgentId,
        target: TargetKey,
        key: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        let s = self.model.lock(self.state, target);
        let action = ActionId(key.0 / 2);
        // IAUS axes: immediate expected damage (small setup prior), then safety.
        let raw = if key.0 % 2 == 0 {
            let damage = f32::from(self.model.damage(s, action).min(s.enemy));
            match action {
                OIL => {
                    if s.oil {
                        0.
                    } else {
                        0.05
                    }
                }
                FIRE => 0.75 * damage / 16.,
                _ => damage / 16.,
            }
        } else if s.hp < self.state.hp {
            0.5
        } else {
            1.
        };
        NormalizedScore::try_new(raw)
    }
}
impl TacticalSearchModel for Encounter<'_> {
    type State = Duel;
    type Action = Move;
    type ChanceKey = bool;
    fn generate_actions(
        &self,
        s: &Duel,
        _: u8,
        out: &mut [RankedAction<Move>],
    ) -> Result<usize, SearchError> {
        if s.ap > 0 {
            return self.seed(*s, out);
        }
        let replies = out.get_mut(..2).ok_or(SearchError::CapacityExceeded)?;
        replies[0].action = (COUNTER, TargetKey::Entity(self.actor.0));
        replies[1].action = (PATCH, s.target.quota_subject());
        for r in replies {
            r.prior = SearchScore::ZERO;
        }
        Ok(2)
    }
    fn apply_action(&self, s: &Duel, m: Move, next: &mut Duel) -> Result<StepKind, SearchError> {
        if s.ap == 0 {
            *next = s.reply(m.0);
            return Ok(StepKind::Terminal);
        }
        if m.0 == FIRE {
            return Ok(StepKind::Chance);
        }
        let (state, kind) = self.resolve(*s, m, true);
        *next = state;
        Ok(kind)
    }
    fn generate_chance_outcomes(
        &self,
        _: &Duel,
        _: Move,
        out: &mut [ChanceOutcome<bool>],
    ) -> Result<usize, SearchError> {
        out.get_mut(..2)
            .ok_or(SearchError::CapacityExceeded)?
            .copy_from_slice(&[
                ChanceOutcome {
                    key: false,
                    weight: 1,
                },
                ChanceOutcome {
                    key: true,
                    weight: 3,
                },
            ]);
        Ok(2)
    }
    fn apply_chance_outcome(
        &self,
        s: &Duel,
        m: Move,
        hit: bool,
        next: &mut Duel,
    ) -> Result<StepKind, SearchError> {
        let (state, kind) = self.resolve(*s, m, hit);
        *next = state;
        Ok(kind)
    }
    fn evaluate(&self, s: &Duel) -> SearchScore {
        s.value()
    }
}

#[derive(Default, Debug, PartialEq, Eq)]
struct Counters {
    incomplete: u64,
    hits: u64,
    cutoffs: u64,
}
struct Plan {
    chosen: Move,
    trace: Option<Json>,
}
impl Encounter<'_> {
    fn reserve(
        &self,
        root: Duel,
        chosen: Move,
        tick: Tick,
        kernel: &mut Kernel<'_, '_>,
        batch: &mut BatchOutput<'_>,
    ) -> Result<Move> {
        let proposal = View {
            model: self,
            state: root,
            proposal: Some(chosen),
        };
        kernel.tick_agent(
            &proposal,
            tick,
            self.actor,
            SimdMode::Scalar4,
            ScoringMode::Exhaustive,
            batch,
            &mut NoopTrace,
            None,
        )?;
        let execution = kernel
            .active_execution(self.actor, ChannelId(0))
            .ok_or("reservation denied")?;
        let action = (execution.action, execution.target);
        assert_eq!(action, chosen);
        Ok(action)
    }

    fn fight(
        &self,
        root: Duel,
        mut action: Move,
        policy: Policy,
        counts: &mut Counters,
        fire_roll: impl Fn(u8) -> u8,
        mut played: Option<&mut Vec<(ActionId, bool)>>,
    ) -> Result<Duel> {
        let mut state = root;

        loop {
            let hit = action.0 != FIRE || fire_roll(2 - state.ap) < 192;
            if let Some(played) = &mut played {
                played.push((action.0, hit));
            }
            let (next, kind) = self.resolve(state, action, hit);
            state = next;
            match kind {
                StepKind::Terminal => break,
                StepKind::ContinueActor => {
                    action = self.choose(state, policy, counts, false)?.chosen;
                }
                StepKind::OpponentReply => {
                    let reply = [COUNTER, PATCH]
                        .into_iter()
                        .min_by_key(|&id| state.reply(id).value())
                        .unwrap();
                    state = state.reply(reply);
                    if let Some(played) = &mut played {
                        played.push((reply, true));
                    }
                    break;
                }
                StepKind::Chance => unreachable!(),
            }
        }
        Ok(state)
    }

    fn choose(
        &self,
        state: Duel,
        policy: Policy,
        counts: &mut Counters,
        trace: bool,
    ) -> Result<Plan> {
        let greedy = if policy == Policy::Greedy {
            let mut seeds = [RankedAction::default(); 12];
            let n = self.seed(state, &mut seeds)?;
            Some(seeds[..n].first().ok_or("no legal seed")?.action)
        } else {
            None
        };
        if let Some(chosen) = greedy
            && !trace
        {
            return Ok(Plan {
                chosen,
                trace: None,
            });
        }
        // Three decision plies: two actor APs and the defender's worst-case reply.
        let budget = SearchBudget {
            max_depth: 3,
            max_actions_per_node: 12,
            max_nodes: 512,
            max_chance_expansions: 128,
            beam_width: 1,
        };
        let mut buffers = TreeSearchBuffers::<Self> {
            states: &mut [Duel::default(); 3],
            frames: &mut [TreeFrame::default(); 4],
            actions: &mut [RankedAction::default(); 36],
            outcomes: &mut [ChanceOutcome::default(); 6],
            paths: &mut [PvStep::default(); 9],
            breakdowns: &mut [ChanceBreakdown::default(); 12],
        };
        let mut steps = [PvStep::default(); 3];
        let mut chance = [ChanceBreakdown::default(); 2];
        let mut pv = PvLine::new(&mut steps, &mut chance);
        let result = tree_search_with_tt_into(
            self,
            &state,
            StepKind::ContinueActor,
            budget,
            Duel::key,
            &mut [TtEntry::EMPTY; 64],
            &mut buffers,
            &mut pv,
        )?;
        // A greedy replay includes a counterfactual PV, excluded from match counters.
        if greedy.is_none() {
            counts.incomplete += u64::from(result.status != SearchStatus::Complete);
            counts.hits += u64::from(result.tt_stats.hits);
            counts.cutoffs += u64::from(result.tt_stats.cutoffs);
        }
        let chosen = greedy.or(result.best_action).ok_or("empty search result")?;
        Ok(Plan {
            chosen,
            trace: trace.then(|| pv_json(&result, &pv, greedy.is_some())),
        })
    }
}
#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
struct Peak {
    turn: u8,
    actor: usize,
    swing: u8,
    searched: bool,
    incomplete: bool,
}
impl Peak {
    fn priority(self) -> (bool, bool, u8) {
        (self.incomplete, self.searched, self.swing)
    }
}
struct Match {
    outcome: Ordering,
    turns: u8,
    digest: blake3::Hash,
    counts: Counters,
    peak: Peak,
    trace: Option<Json>,
}
impl Match {
    fn score(&self, leg: usize) -> f64 {
        match self.outcome {
            Ordering::Equal => 0.5,
            Ordering::Greater => (1 - leg) as f64,
            Ordering::Less => leg as f64,
        }
    }
}

fn play(
    brain: &CompiledBrain<'_>,
    seed: u64,
    leg: usize,
    policies: [Policy; 2],
    detailed: bool,
) -> Result<Match> {
    let mut board = Board::new(seed)?;
    let mut counts = Counters::default();
    let mut peak = Peak::default();
    let mut trace = None;
    let mut turns = 0;
    for turn in 1..=LAST_TURN {
        turns = turn;
        let side = usize::from((turn - 1) % 2);
        let policy = policies[side ^ leg];
        // One reservation window per squad turn. A granted pair remains leased
        // through the ally's decision. No lease survives the change of initiative.
        let mut kernel = Kernel::new_owned(brain, KernelConfig::for_brain(brain, 2, 4))?;
        let mut batch = kernel.alloc_batch_output(false);
        for slot in 0..2 {
            let actor = 2 * side + slot;
            let agent = AgentId(actor as u64);
            let start = board.units[actor];
            if start.hp == 0 {
                continue;
            }
            let choices = board.targets(actor, &kernel)?;
            if choices.is_empty() {
                continue;
            }
            kernel.spawn_agent(agent, PhaseSlot(0))?;
            let model = Encounter {
                brain,
                board: &board,
                actor: agent,
                choices: &choices,
            };
            let root = Duel {
                ap: 2,
                hp: start.hp,
                ..Duel::default()
            };
            let before = counts.incomplete;
            let plan = model.choose(root, policy, &mut counts, detailed)?;
            let tick = Tick(slot as u64);
            let event = |kind, ordinal| draw(seed, actor, turn, kind, ordinal);
            let explain = if detailed {
                let view = View {
                    model: &model,
                    state: root,
                    proposal: None,
                };
                let options = SelectionPolicy::TopKSoftmax {
                    k: 12,
                    temperature: UtilityValue::ZERO,
                    min_score_ratio: NormalizedScore::ZERO,
                    seed: u64::from(event(Event::Explain, 0)),
                    resample_incumbent: false,
                };
                Some(kernel.explain_agent_scoring_with_options(agent, &view, tick, options, None)?)
            } else {
                None
            };
            let action = model.reserve(root, plan.chosen, tick, &mut kernel, &mut batch)?;
            let mut played = Vec::new();
            let state = model.fight(
                root,
                action,
                policy,
                &mut counts,
                |ap| event(Event::FireHit, ap),
                detailed.then_some(&mut played),
            )?;
            let enemy = action.1.entity().unwrap() as usize;
            let defender = board.units[enemy];
            board.units[actor] = Unit {
                hp: state.hp,
                at: state.target.cell().unwrap(),
            };
            board.units[enemy].hp = state.enemy;
            board.grid.set_cell(
                FUEL,
                defender.at,
                if state.oil {
                    UtilityValue::ONE
                } else {
                    UtilityValue::ZERO
                },
            )?;
            if state.ignited {
                board
                    .grid
                    .set_cell(HEAT, defender.at, UtilityValue::try_new(8.)?)?;
            }
            let candidate = Peak {
                turn,
                actor,
                swing: defender.hp.abs_diff(state.enemy) + start.hp.abs_diff(state.hp),
                searched: policy == Policy::Lookahead,
                incomplete: counts.incomplete != before,
            };
            if peak.turn == 0 || candidate.priority() > peak.priority() {
                peak = candidate;
                if let Some(report) = explain {
                    trace = Some(object([
                        ("turn", turn.into()),
                        ("actor_id", actor.into()),
                        ("policy", policy.name().into()),
                        ("target", target_json(state.target)),
                        (
                            "state_digest",
                            board.digest(turn).to_hex().to_string().into(),
                        ),
                        (
                            "played",
                            array(played.into_iter().map(|(id, hit)| {
                                object([("action_id", id.0.into()), ("hit", hit.into())])
                            })),
                        ),
                        ("pv", plan.trace.unwrap()),
                        ("explain", explain_json(report, action)),
                    ]));
                }
            }
        }
        let tick = u64::from(turn);
        board
            .grid
            .step_slice(Tick(tick), u32::MAX, SimdMode::Scalar4)?;
        let prepared = board.grid.prepare_commit(Tick(tick + 1))?;
        board.grid.publish_commit(prepared);
        if board.health(0) == 0 || board.health(1) == 0 {
            break;
        }
    }
    Ok(Match {
        outcome: board.health(0).cmp(&board.health(1)),
        turns,
        digest: board.digest(turns),
        counts,
        peak,
        trace,
    })
}

// Restricted JSON value set. Keep integers (especially seeds) lossless, escape
// all control characters, and use null for undefined statistical quantities.
#[derive(Debug, PartialEq)]
enum Json {
    Null,
    Bool(bool),
    Number(String),
    Text(String),
    Array(Vec<Json>),
    Object(Vec<(&'static str, Json)>),
}
fn object<const N: usize>(entries: [(&'static str, Json); N]) -> Json {
    Json::Object(entries.into())
}
fn array(items: impl IntoIterator<Item = Json>) -> Json {
    Json::Array(items.into_iter().collect())
}
macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl From<$t> for Json {
            fn from(v: $t) -> Self { Self::Number(v.to_string()) }
        }
    )*};
}
numbers!(u8, u16, u32, u64, u128, usize, i64);
impl From<f64> for Json {
    fn from(v: f64) -> Self {
        if v.is_finite() {
            Self::Number(v.to_string())
        } else {
            Self::Null
        }
    }
}
impl From<f32> for Json {
    fn from(v: f32) -> Self {
        if v.is_finite() {
            Self::Number(v.to_string())
        } else {
            Self::Null
        }
    }
}
impl From<bool> for Json {
    fn from(v: bool) -> Self {
        Self::Bool(v)
    }
}
impl From<String> for Json {
    fn from(v: String) -> Self {
        Self::Text(v)
    }
}
impl From<&str> for Json {
    fn from(v: &str) -> Self {
        Self::Text(v.to_owned())
    }
}
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(v: Option<T>) -> Self {
        v.map_or(Self::Null, Into::into)
    }
}
fn quote(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0'..='\x1f' => write!(out, "\\u{:04x}", c as u32).unwrap(),
            _ => out.push(c),
        }
    }
    out.push('"');
}
impl Json {
    fn render(&self) -> String {
        let mut out = String::new();
        self.emit(&mut out, 0);
        out.push('\n');
        out
    }
    fn emit(&self, out: &mut String, depth: usize) {
        let newline = |s: &mut String, n: usize| {
            s.push('\n');
            s.extend(std::iter::repeat_n(' ', n * 2));
        };
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Number(n) => out.push_str(n),
            Self::Text(s) => quote(out, s),
            Self::Array(items) => {
                out.push('[');
                let multiline = items
                    .iter()
                    .any(|v| matches!(v, Self::Array(_) | Self::Object(_)));
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if multiline {
                        newline(out, depth + 1);
                    } else if i > 0 {
                        out.push(' ');
                    }
                    item.emit(out, depth + 1);
                }
                if multiline {
                    newline(out, depth);
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                for (i, (key, val)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, depth + 1);
                    quote(out, key);
                    out.push_str(": ");
                    val.emit(out, depth + 1);
                }
                if !entries.is_empty() {
                    newline(out, depth);
                }
                out.push('}');
            }
        }
    }
}
fn target_json(target: TargetKey) -> Json {
    let cell = target
        .cell()
        .map(|c| array([c.local_x.into(), c.local_y.into(), c.floor.into()]));
    object([("cell", cell.into()), ("entity", target.entity().into())])
}
fn pv_json(result: &SearchResult<Move>, pv: &PvLine<'_, Move, bool>, counterfactual: bool) -> Json {
    object([
        ("status", format!("{:?}", result.status).into()),
        ("best_score", result.best_score.0.into()),
        ("counterfactual", counterfactual.into()),
        (
            "steps",
            array(pv.steps().iter().map(|s| {
                object([
                    ("action_id", s.action.0.0.into()),
                    ("target", target_json(s.action.1)),
                    ("kind", format!("{:?}", s.step_kind).into()),
                    ("score", s.resulting_score.0.into()),
                ])
            })),
        ),
        (
            "chance",
            array(pv.chance().iter().map(|c| {
                object([
                    ("hit", c.key.into()),
                    ("weight", c.weight.into()),
                    ("total_weight", c.total_weight.into()),
                    ("score", c.branch_score.0.into()),
                ])
            })),
        ),
    ])
}
fn explain_json(mut report: AgentExplanation, played: Move) -> Json {
    report.candidates.sort_by_key(|r| r.rank.unwrap_or(u8::MAX));
    // This encounter uses one channel. Ranked finalists are unique pairs.
    array(
        report
            .candidates
            .iter()
            .filter(|r| r.rank.is_some_and(|rank| rank < 3) || (r.action, r.target) == played)
            .map(|r| {
                object([
                    ("action_id", r.action.0.into()),
                    ("target", target_json(r.target)),
                    ("score", r.final_utility.get().into()),
                    ("rank", r.rank.into()),
                    (
                        "selection_probability",
                        r.selection_probability.get().into(),
                    ),
                    ("disposition", format!("{:?}", r.disposition).into()),
                    (
                        "considerations",
                        array(report.considerations_for(r).iter().map(|a| {
                            object([
                                ("source", format!("{:?}", a.source).into()),
                                ("raw_input", a.raw_input.into()),
                                ("normalized_t", a.normalized_t.into()),
                                ("curve_y", a.curve_y.into()),
                                ("evaluated", a.evaluated.into()),
                            ])
                        })),
                    ),
                ])
            }),
    )
}

// 0.975 quantiles for small df, then the Cornish-Fisher expansion through
// fourth order in 1/df (absolute error below 1e-6 at the crossover).
fn t95(df: u32) -> f64 {
    const SMALL: [f64; 30] = [
        12.70620474,
        4.30265273,
        3.18244631,
        2.77644511,
        2.57058184,
        2.44691185,
        2.36462425,
        2.30600414,
        2.26215716,
        2.22813885,
        2.20098516,
        2.17881283,
        2.16036866,
        2.14478669,
        2.13144955,
        2.11990530,
        2.10981558,
        2.10092204,
        2.09302405,
        2.08596345,
        2.07961384,
        2.07387307,
        2.06865761,
        2.06389856,
        2.05953855,
        2.05552944,
        2.05183052,
        2.04840714,
        2.04522964,
        2.04227246,
    ];
    if df <= 30 {
        return SMALL[df as usize - 1];
    }
    let z = 1.959963984540054;
    let x = z * z;
    let r = 1. / f64::from(df);
    let a = (x + 1.) / 4.;
    let b = (5. * x * x + 16. * x + 3.) / 96.;
    let c = (((3. * x + 19.) * x + 17.) * x - 15.) / 384.;
    let d = ((((79. * x + 776.) * x + 1482.) * x - 1920.) * x - 945.) / 92160.;
    z * (1. + r * (a + r * (b + r * (c + r * d))))
}
#[derive(Default)]
struct Paired {
    n: u32,
    mean: f64,
    m2: f64,
}
impl Paired {
    fn add(&mut self, s0: f64, s1: f64) {
        self.n += 1;
        let d = s0 + s1 - 1.;
        let gap = d - self.mean;
        self.mean += gap / f64::from(self.n);
        self.m2 += gap * (d - self.mean);
    }
    fn interval(&self) -> Option<(f64, f64, [f64; 2])> {
        if self.n < 2 {
            return None;
        }
        let sd = verim::sqrt_f64(self.m2 / f64::from(self.n - 1));
        let se = sd / verim::sqrt_f64(f64::from(self.n));
        let margin = t95(self.n - 1) * se;
        Some((sd, se, [self.mean - margin, self.mean + margin]))
    }
}
struct Anomaly {
    index: u32,
    leg: usize,
    reason: &'static str,
    priority: (bool, bool, bool, u8),
    digest: blake3::Hash,
}
fn replay(
    brain: &CompiledBrain<'_>,
    policies: [Policy; 2],
    seed: u64,
    leg: usize,
    anomaly: Option<&Anomaly>,
) -> Result<Json> {
    let game = play(brain, seed, leg, policies, true)?;
    let mut args = vec![
        "--replay".into(),
        seed.to_string().into(),
        "--leg".into(),
        leg.to_string().into(),
    ];
    for (i, flag) in ["--policy-a", "--policy-b"].iter().enumerate() {
        if policies[i] != DEFAULT_POLICIES[i] {
            args.extend([(*flag).into(), policies[i].name().into()]);
        }
    }
    let mut fields = vec![
        ("pair_seed", seed.into()),
        ("leg", leg.into()),
        ("policy_a", policies[0].name().into()),
        ("policy_b", policies[1].name().into()),
        ("a_score", game.score(leg).into()),
        ("turns", game.turns.into()),
        ("digest", game.digest.to_hex().to_string().into()),
        ("replay_args", array(args)),
    ];
    if let Some(a) = anomaly {
        if a.digest != game.digest {
            return Err("replay diverged".into());
        }
        fields.extend([("pair_index", a.index.into()), ("reason", a.reason.into())]);
    }
    let Some(Json::Object(trace)) = game.trace else {
        return Err("missing peak trace".into());
    };
    fields.extend(trace);
    Ok(Json::Object(fields))
}
fn evaluate(opts: &Options) -> Result<Json> {
    let brain = brain()?;
    if let Some((seed, leg)) = opts.replay {
        return replay(&brain, opts.policies, seed, leg, None);
    }
    let mut stats = Paired::default();
    let mut wdl = [0u64; 3];
    let mut side_wins = [0u64; 2];
    let mut turns = 0u64;
    let mut counts = Counters::default();
    let mut hasher = blake3::Hasher::new();
    let mut top: Vec<Anomaly> = Vec::with_capacity(6);
    for index in 0..opts.pairs {
        let seed = opts.seed.wrapping_add(u64::from(index));
        let games = [
            play(&brain, seed, 0, opts.policies, false)?,
            play(&brain, seed, 1, opts.policies, false)?,
        ];
        let scores = [games[0].score(0), games[1].score(1)];
        stats.add(scores[0], scores[1]);
        for (leg, game) in games.into_iter().enumerate() {
            let score = scores[leg];
            wdl[2 - (score * 2.) as usize] += 1;
            if game.outcome != Ordering::Equal {
                side_wins[usize::from(game.outcome == Ordering::Less)] += 1;
            }
            turns += u64::from(game.turns);
            counts.incomplete += game.counts.incomplete;
            counts.hits += game.counts.hits;
            counts.cutoffs += game.counts.cutoffs;
            hasher.update(&seed.to_le_bytes());
            hasher.update(&[leg as u8, (score * 2.) as u8, game.turns]);
            hasher.update(game.digest.as_bytes());
            let loss = score == 0.;
            let swing = scores[0] != scores[1];
            let incomplete = game.peak.incomplete;
            let reason = if incomplete {
                "incomplete_search"
            } else if loss {
                "policy_a_loss"
            } else if swing {
                "side_swap_swing"
            } else {
                "peak_exchange"
            };
            let priority = (incomplete, loss, swing, game.peak.swing);
            if top.len() < 5 || priority > top.last().unwrap().priority {
                top.push(Anomaly {
                    index,
                    leg,
                    reason,
                    priority,
                    digest: game.digest,
                });
                top.sort_by_key(|a| std::cmp::Reverse(a.priority));
                top.truncate(5);
            }
        }
    }
    let anomalies = top
        .iter()
        .map(|a| {
            replay(
                &brain,
                opts.policies,
                opts.seed.wrapping_add(u64::from(a.index)),
                a.leg,
                Some(a),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let matches = 2 * u64::from(opts.pairs);
    let ci = stats.interval();
    Ok(object([
        ("pairs", opts.pairs.into()),
        ("matches", matches.into()),
        ("seed", opts.seed.into()),
        ("policy_a", opts.policies[0].name().into()),
        ("policy_b", opts.policies[1].name().into()),
        ("paired_delta", stats.mean.into()),
        ("sd", ci.map(|v| v.0).into()),
        ("se", ci.map(|v| v.1).into()),
        ("ci95", ci.map(|v| array(v.2.map(Json::from))).into()),
        ("a_wdl", array(wdl.map(Json::from))),
        ("b_wdl", array(wdl.into_iter().rev().map(Json::from))),
        (
            "side0_win_rate",
            (side_wins[0] as f64 / matches as f64).into(),
        ),
        (
            "side1_win_rate",
            (side_wins[1] as f64 / matches as f64).into(),
        ),
        ("mean_turns", (turns as f64 / matches as f64).into()),
        ("incomplete_searches", counts.incomplete.into()),
        ("tt_hits", counts.hits.into()),
        ("tt_cutoffs", counts.cutoffs.into()),
        ("digest", hasher.finalize().to_hex().to_string().into()),
        ("anomalies", array(anomalies)),
    ]))
}
fn main() -> Result<()> {
    let _fp = verim::fp_guard::DeterministicFpGuard::enter();
    let opts = parse(std::env::args().skip(1))?;
    let start = Instant::now();
    let mut report = evaluate(&opts)?;
    if let Json::Object(fields) = &mut report {
        fields.push(("elapsed_ms", start.elapsed().as_millis().into()));
    }
    let output = report.render();
    if let Some(path) = opts.output {
        std::fs::write(path, &output)?;
    }
    print!("{output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field<'a>(value: &'a Json, key: &str) -> &'a Json {
        let Json::Object(fields) = value else {
            panic!("expected object")
        };
        fields
            .iter()
            .find(|f| f.0 == key)
            .map(|f| &f.1)
            .unwrap_or_else(|| panic!("missing {key}"))
    }
    fn items(value: &Json) -> &[Json] {
        let Json::Array(values) = value else {
            panic!("expected array")
        };
        values
    }
    fn options(args: &str) -> Options {
        parse(args.split_whitespace().map(str::to_owned)).unwrap()
    }

    #[test]
    fn deterministic_json_and_digest_match_across_runs() -> Result<()> {
        let _fp = DeterministicFpGuard::enter();
        let opts = options("--pairs 4 --seed 0x5EED_0300");
        // The CLI adds elapsed_ms after evaluation.
        let first = evaluate(&opts)?;
        let second = evaluate(&opts)?;
        assert_eq!(field(&first, "digest"), field(&second, "digest"));
        assert_eq!(first.render(), second.render());
        assert_ne!(
            field(&first, "digest"),
            field(&evaluate(&options("--pairs 4 --seed 0"))?, "digest")
        );
        assert_eq!(field(&first, "incomplete_searches"), &Json::from(0u64));
        for key in ["tt_hits", "tt_cutoffs"] {
            assert_ne!(field(&first, key), &Json::from(0u64));
        }
        Ok(())
    }
    #[test]
    fn event_addresses_survive_side_swaps_and_skipped_draws() {
        let sample = |actor, turn, ap| {
            (
                event_key(33, actor, turn, Event::FireHit, ap),
                draw(33, actor, turn, Event::FireHit, ap),
            )
        };
        for slot in 0..2 {
            for round in 1..=3 {
                let first = round * 2 - 1;
                let expected = sample(slot, first, 1);
                for leg in 0..2 {
                    let side = 1 ^ leg;
                    let actor = 2 * side + slot;
                    let turn = first + side as u8;
                    assert_eq!(sample(actor, turn, 1), expected);
                    let _prior = sample(actor, turn, 0);
                    assert_eq!(sample(actor, turn, 1), expected);
                    assert_ne!(sample(actor, turn + 2, 1).0, expected.0);
                    assert_ne!(sample(actor, turn, 0).0, expected.0);
                }
            }
        }
    }
    #[test]
    fn mirror_match_is_side_swap_symmetric() -> Result<()> {
        let _fp = DeterministicFpGuard::enter();
        let brain = brain()?;
        for policy in [Policy::Lookahead, Policy::Greedy] {
            let mut opts = options("--pairs 6");
            opts.policies = [policy; 2];
            for seed in opts.seed..opts.seed + 6 {
                let a = play(&brain, seed, 0, opts.policies, false)?;
                let b = play(&brain, seed, 1, opts.policies, false)?;
                assert_eq!(a.digest, b.digest);
                assert_eq!(a.counts, b.counts);
                assert_eq!(a.score(0) + b.score(1), 1.);
            }
            let report = evaluate(&opts)?;
            assert_eq!(field(&report, "paired_delta"), &Json::from(0.));
            assert_eq!(field(&report, "a_wdl"), field(&report, "b_wdl"));
            assert_eq!(field(&report, "ci95"), &array([0., 0.].map(Json::from)));
        }
        Ok(())
    }
    #[test]
    fn replay_reproduces_anomaly_digest_and_traces() -> Result<()> {
        let _fp = DeterministicFpGuard::enter();
        for args in [
            "--pairs 3",
            "--pairs 1 --policy-a greedy_1step --seed 18446744073709551615",
        ] {
            let report = evaluate(&options(args))?;
            let anomalies = items(field(&report, "anomalies"));
            assert!((1..=5).contains(&anomalies.len()));
            for anomaly in anomalies {
                let args = items(field(anomaly, "replay_args"))
                    .iter()
                    .map(|arg| match arg {
                        Json::Text(s) => s.clone(),
                        _ => panic!("expected argument"),
                    });
                let replay = evaluate(&parse(args)?)?;
                for key in [
                    "digest",
                    "state_digest",
                    "turn",
                    "actor_id",
                    "played",
                    "pv",
                    "explain",
                    "a_score",
                ] {
                    assert_eq!(field(anomaly, key), field(&replay, key));
                }
                assert!(!items(field(field(&replay, "pv"), "steps")).is_empty());
                let rows = items(field(&replay, "explain"));
                let first = &items(field(&replay, "played"))[0];
                assert_eq!(
                    rows.iter()
                        .filter(|row| field(row, "action_id") == field(first, "action_id")
                            && field(row, "target") == field(&replay, "target"))
                        .count(),
                    1
                );
                let top = &rows[0];
                assert_eq!(field(top, "rank"), &Json::from(0u8));
                assert_eq!(field(top, "selection_probability"), &Json::from(1.));
                assert_eq!(items(field(top, "considerations")).len(), 2);
            }
        }
        Ok(())
    }
    #[test]
    fn paired_ci_math_matches_known_values() {
        let _fp = DeterministicFpGuard::enter();
        for (df, reference) in [
            (1, 12.70620474),
            (24, 2.06389856),
            (31, 2.03951345),
            (499, 1.96472939),
            (10000, 1.96020124),
        ] {
            assert!(verim::abs_f64(t95(df) - reference) < 1e-6, "df={df}");
        }
        let mut p = Paired::default();
        p.add(0., 0.);
        assert_eq!(p.interval(), None);
        p.add(1., 0.);
        p.add(1., 1.);
        let (sd, se, [lo, hi]) = p.interval().unwrap();
        assert_eq!(p.mean, 0.);
        assert_eq!(sd, 1.);
        assert!(verim::abs_f64(se - 0.57735026919) < 1e-10);
        assert_eq!(lo, -hi);
        assert!(verim::abs_f64(hi - 2.4841377) < 1e-6);
        p.add(0.5, 1.);
        assert_eq!(p.mean, 0.125);
    }
    #[test]
    fn json_escapes_keys_values_and_preserves_numbers() {
        let value = object([
            ("\"\\", "\0\u{1f}\n\r\t🦀".into()),
            (
                "items",
                array([
                    true.into(),
                    u64::MAX.into(),
                    f64::NAN.into(),
                    f32::INFINITY.into(),
                    array([]),
                    object([]),
                ]),
            ),
        ]);
        assert_eq!(
            value.render(),
            concat!(
                "{\n",
                r#"  "\"\\": "\u0000\u001f\n\r\t🦀","#,
                "\n",
                r#"  "items": ["#,
                "\n    true,\n    18446744073709551615,\n    null,\n    null,\n    [],\n    {}\n  ]\n}\n"
            )
        );
    }
    #[test]
    fn setup_beats_immediate_damage_and_heat_changes_the_vantage() -> Result<()> {
        let _fp = DeterministicFpGuard::enter();
        let brain = brain()?;
        let mut board = Board::new(0)?;
        board.grid.clear_layer(FUEL)?;
        let mut kernel = Kernel::new_owned(&brain, KernelConfig::for_brain(&brain, 2, 4))?;
        let choices = board.targets(0, &kernel)?;
        assert_eq!(choices.len(), 4);
        let root = Duel {
            hp: HP,
            ap: 2,
            ..Duel::default()
        };
        let choose = |board: &Board, policy| {
            let model = Encounter {
                brain: &brain,
                board,
                actor: AgentId(0),
                choices: &choices,
            };
            model.choose(root, policy, &mut Counters::default(), true)
        };
        let plan = choose(&board, Policy::Lookahead)?;
        assert_eq!(plan.chosen, (OIL, TargetKey::positioned(bay(0, 0), 2)));
        let pv = plan.trace.unwrap();
        let steps = items(field(&pv, "steps"));
        assert_eq!(field(&steps[1], "action_id"), &Json::from(FIRE.0));
        assert_eq!(field(&steps[2], "action_id"), &Json::from(PATCH.0));
        assert_eq!(items(field(&pv, "chance")).len(), 2);
        assert_eq!(choose(&board, Policy::Greedy)?.chosen.0, FIRE);

        board
            .grid
            .set_cell(HEAT, bay(0, 0), UtilityValue::try_new(4.)?)?;
        let hot = choose(&board, Policy::Lookahead)?;
        assert_eq!(hot.chosen, (OIL, TargetKey::positioned(bay(0, 2), 2)));
        let model = Encounter {
            brain: &brain,
            board: &board,
            actor: AgentId(0),
            choices: &choices,
        };
        kernel.spawn_agent(AgentId(0), PhaseSlot(0))?;
        let mut batch = kernel.alloc_batch_output(false);
        let view = View {
            model: &model,
            state: root,
            proposal: None,
        };
        let report = kernel.explain_agent_scoring_with_options(
            AgentId(0),
            &view,
            Tick(0),
            SelectionPolicy::TopKSoftmax {
                k: 12,
                temperature: UtilityValue::ZERO,
                min_score_ratio: NormalizedScore::ZERO,
                seed: 0,
                resample_incumbent: false,
            },
            None,
        )?;
        let played = model.reserve(root, hot.chosen, Tick(0), &mut kernel, &mut batch)?;
        let explanation = explain_json(report, played);
        let rows = items(&explanation);
        assert_eq!(rows.len(), 4);
        assert_eq!(field(&rows[3], "action_id"), &Json::from(OIL.0));
        assert_eq!(field(&rows[3], "target"), &target_json(played.1));
        assert_eq!(kernel.active_leases().len(), 2);
        let remaining = board.targets(1, &kernel)?;
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].target, TargetKey::positioned(bay(0, 1), 3));
        Ok(())
    }

    #[test]
    fn cli_validates_pairs_and_replay() {
        assert_eq!(options("").pairs, 500);
        assert_eq!(options("--quick").pairs, 25);
        for invalid in [
            "--pairs 0",
            "--pairs",
            "--policy-a unknown",
            "--replay 42",
            "--leg 1",
            "--replay 42 --leg 2",
            "--other",
        ] {
            assert!(parse(invalid.split_whitespace().map(str::to_owned)).is_err());
        }
    }
}
