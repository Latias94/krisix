//! Task A. All four adapters consume the same frozen, target-paired axes.
use std::hash::{DefaultHasher, Hash, Hasher};

use emergent::prelude::{
    Consideration, DecisionMaker, EvaluatorProduct, NoTask, Reasoner, ReasonerBuilder,
    ReasonerState, ReasonerStateSelector,
};
use krisix::{
    brain::{Aggregation, CompiledBrain, InputSource, QuotaKeying, ResponseCurve},
    error::KrisixError,
    iaus::{ScoredCandidate, ScoringMode, score_scope_top_k_into},
    identity::{ActionId, AgentId, InputKey, SlotId, TargetKey},
    intent::UnhandledCompletionPolicy,
    score::NormalizedScore,
    tick::TickDelta,
    world::{Candidate, CandidateBatch, WorldView},
};
use krisix_cook::builder::{ActionDraft, BrainBuilder};
use verim::simd::SimdMode;

use super::{CHANNEL, Population, Samples, agent, counted};

type Pair = (ActionId, TargetKey);
type Winner = Option<Pair>;
const ORDER: [u32; 4] = [1, 2, 3, 4];

#[derive(Clone, Copy)]
enum Inputs {
    Generated(u64),
    Tie,
    PartialVeto,
    Veto,
}

impl Inputs {
    #[inline]
    fn read(self, agent: AgentId, target: TargetKey, axis: u16) -> f32 {
        let TargetKey::Slot(SlotId(slot)) = target else {
            unreachable!()
        };
        let tick = match self {
            Self::Generated(tick) => tick,
            Self::Tie => return 0.5,
            // (0, 3) must beat both (0, 4) and (1, 1) after two vetoes.
            Self::PartialVeto => return if axis == 2 && slot < 3 { 0.0 } else { 1.0 },
            // Exactly one zero factor in each otherwise perfect product.
            Self::Veto => return if axis % 4 == 2 { 0.0 } else { 1.0 },
        };
        let mix = agent.0.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ u64::from(slot).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ u64::from(axis).wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ tick.wrapping_mul(0x517C_C1B7_2722_0A95);
        ((mix >> 48) as f32) / 65535.0
    }
}

struct World {
    inputs: Inputs,
    targets: [Candidate; 4],
}

impl World {
    fn new(inputs: Inputs, order: [u32; 4]) -> Self {
        Self {
            inputs,
            targets: order.map(|s| Candidate {
                target: TargetKey::Slot(SlotId(s)),
            }),
        }
    }
}

impl WorldView for World {
    fn read_input(
        &self,
        id: AgentId,
        target: TargetKey,
        input: InputKey,
    ) -> Result<NormalizedScore, KrisixError> {
        NormalizedScore::try_new(self.inputs.read(id, target, input.0))
    }

    fn read_input_batch(
        &self,
        id: AgentId,
        targets: &[TargetKey],
        input: InputKey,
        out: &mut [f32],
    ) -> Result<(), KrisixError> {
        let out = out
            .get_mut(..targets.len())
            .ok_or(KrisixError::CapacityExceeded)?;
        for (x, &target) in out.iter_mut().zip(targets) {
            *x = self.inputs.read(id, target, input.0);
        }
        Ok(())
    }

    fn gather_candidates(&self, _: AgentId, _: ActionId) -> CandidateBatch<'_> {
        CandidateBatch(&self.targets)
    }
}

fn scalar(world: &World, id: AgentId) -> Winner {
    let mut best = None;
    let mut highest = 0.0;
    for a in 0..4 {
        for Candidate { target } in world.targets {
            let mut product = 1.0;
            for axis in 0..4 {
                let x = world.inputs.read(id, target, 4 * a + axis);
                product *= x * x;
            }
            let pair = (ActionId(a), target);
            if product > highest || (product == highest && best.is_some_and(|old| pair < old)) {
                highest = product;
                best = Some(pair);
            }
        }
    }
    best
}

struct Quadratic(TargetKey, u16);
type Memory = (AgentId, Inputs);

impl Consideration<Memory> for Quadratic {
    fn score(&self, &(id, inputs): &Memory) -> f32 {
        let x = inputs.read(id, self.0, self.1);
        x * x
    }
}

struct Canonical;

impl ReasonerStateSelector<Memory, Pair> for Canonical {
    fn select_state(&self, _: &Memory, states: &[(&Pair, f32)]) -> Winner {
        states
            .iter()
            .filter(|(_, score)| *score > 0.0)
            .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
            .map(|&(pair, _)| *pair)
    }
}

fn reasoner(world: &World) -> Reasoner<Memory, Pair> {
    let mut builder = ReasonerBuilder::default();
    for a in 0..4 {
        for Candidate { target } in world.targets {
            let mut product = EvaluatorProduct::default();
            for axis in 0..4 {
                product = product.consideration(Quadratic(target, 4 * a + axis));
            }
            builder = builder.state((ActionId(a), target), ReasonerState::new(product, NoTask));
        }
    }
    builder.build_with_state_selector(Canonical)
}

fn brain(agents: usize) -> CompiledBrain<'static> {
    let mut b = BrainBuilder::new(1, 1);
    let root = b.add_scope("root", None, UnhandledCompletionPolicy::Stay);
    // A non-binding one-tick lease exercises expiry and leaves no incumbent tie bias.
    let pool = b.add_quota_pool("channel", agents as u32, QuotaKeying::Global);
    for a in 0..4 {
        let mut draft = ActionDraft::new(CHANNEL)
            .targeted(true)
            .priority(10)
            .quota(pool, TickDelta(1))
            .aggregation(Aggregation::Product);
        for axis in 0..4 {
            draft = draft.consideration(
                InputSource::TargetPaired(InputKey(a * 4 + axis)),
                ResponseCurve::Polynomial {
                    exponent: 2,
                    y0: NormalizedScore::ZERO,
                    y1: NormalizedScore::ONE,
                },
            );
        }
        let action = b.add_action(&format!("a{a}"), draft);
        b.scope_action(root, action);
    }
    b.build().unwrap().brain
}

fn iaus(brain: &CompiledBrain<'_>, world: &World, id: AgentId) -> Winner {
    let mut top = [ScoredCandidate::default()];
    let n = score_scope_top_k_into(
        brain,
        brain.root_scope(),
        CHANNEL,
        id,
        world,
        SimdMode::Auto,
        ScoringMode::Pruned,
        &mut [TargetKey::None; 4],
        None,
        None,
        &mut top,
    )
    .unwrap();
    (n == 1).then_some((top[0].action, top[0].target))
}

fn digest(winners: &[Winner]) -> u64 {
    let mut h = DefaultHasher::new();
    winners.hash(&mut h);
    h.finish()
}

#[derive(Default)]
struct Timings {
    scalar: Samples,
    iaus: Samples,
    full: Samples,
    emergent: Samples,
}

fn compare(agents: usize, mut world: World, reps: usize, samples: bool) -> Vec<Winner> {
    let (brain, cook) = counted(|| brain(agents));
    let (mut population, spawn) = counted(|| Population::new(&brain, agents, agents));
    let (mut ai, build) = counted(|| reasoner(&world));
    let mut reference = vec![None; agents];
    let mut ranked = vec![None; agents];
    let mut committed = vec![None; agents];
    let mut decisions = vec![None; agents];
    let mut times = Timings::default();
    for tick in 0..=reps {
        if tick > 0 {
            world.inputs = Inputs::Generated(tick as u64);
        }
        times.scalar.measure(|| {
            for (i, slot) in reference.iter_mut().enumerate() {
                *slot = scalar(&world, agent(i));
            }
        });
        times.iaus.measure(|| {
            for (i, slot) in ranked.iter_mut().enumerate() {
                *slot = iaus(&brain, &world, agent(i));
            }
        });
        times.full.measure(|| population.tick(&world, tick as u64));
        times.emergent.measure(|| {
            for (i, slot) in decisions.iter_mut().enumerate() {
                let mut memory = (agent(i), world.inputs);
                // A selector returning None leaves the prior active state untouched.
                // Clear it before reusing this stateless reasoner for a different agent.
                ai.change_active_state(None, &mut memory, true).unwrap();
                *slot = ai.decide(&mut memory);
            }
        });
        for (i, slot) in committed.iter_mut().enumerate() {
            *slot = population.execution(i).map(|e| (e.action, e.target));
        }
        assert_eq!(
            population.kernel.active_leases().len(),
            reference.iter().flatten().count()
        );
        let expected = digest(&reference);
        for (name, actual) in [
            ("IAUS", &ranked),
            ("Kernel", &committed),
            ("emergent", &decisions),
        ] {
            for (i, (got, want)) in actual.iter().zip(&reference).enumerate() {
                assert_eq!(got, want, "Task A {name} tick={tick} agent={:?}", agent(i));
            }
            assert_eq!(digest(actual), expected, "Task A {name} tick={tick}");
        }
    }
    if reps > 0 && !cfg!(test) {
        println!(
            "[Task A: {agents} agents x 4act x 4tgt x 4axis] common_judge=PASS (tick 0 + {reps} timed ticks, exact pairs + digests, tie/veto/permutation)"
        );
        times
            .scalar
            .report("A", "scalar", "handwritten scalar", 0, 1, samples);
        times.iaus.report(
            "A",
            "krisix_iaus",
            "krisix stateless IAUS (K=1)",
            cook,
            1,
            samples,
        );
        times.full.report(
            "A",
            "krisix_kernel",
            "krisix full Kernel (arbitration, channels, leases, intents)",
            cook + spawn,
            1,
            samples,
        );
        times.emergent.report(
            "A",
            "emergent",
            "emergent 1.9.0 Reasoner (exact f32, lowest pair on ties)",
            build,
            1,
            samples,
        );
    }
    reference
}

fn edges() {
    let permuted = [4, 2, 1, 3];
    for order in [ORDER, permuted] {
        let tied = compare(1, World::new(Inputs::Tie, order), 0, false);
        assert_eq!(tied, [Some((ActionId(0), TargetKey::Slot(SlotId(1))))]);
        let partial = compare(1, World::new(Inputs::PartialVeto, order), 0, false);
        assert_eq!(partial, [Some((ActionId(0), TargetKey::Slot(SlotId(3))))]);
        assert_eq!(
            compare(1, World::new(Inputs::Veto, order), 0, false),
            [None]
        );
    }
    let generated = |order| compare(32, World::new(Inputs::Generated(0), order), 0, false);
    assert_eq!(generated(ORDER), generated(permuted));
}

pub(super) fn run(agents: usize, reps: usize, samples: bool) {
    edges();
    compare(
        agents,
        World::new(Inputs::Generated(0), ORDER),
        reps,
        samples,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use verim::fp_guard::DeterministicFpGuard;

    #[test]
    fn four_way_tie_veto_and_permutation() {
        let _guard = DeterministicFpGuard::enter();
        edges();
    }

    #[test]
    fn selector_distinguishes_adjacent_scores_in_either_order() {
        let memory = (agent(0), Inputs::Tie);
        let low = (ActionId(0), TargetKey::Slot(SlotId(1)));
        let high = (ActionId(1), TargetKey::Slot(SlotId(2)));
        for scores in [[(&low, 0.5), (&high, 0.5)], [(&high, 0.5), (&low, 0.5)]] {
            assert_eq!(Canonical.select_state(&memory, &scores), Some(low));
            let adjacent = scores.map(|(k, x)| (k, if *k == high { x.next_up() } else { x }));
            assert_eq!(Canonical.select_state(&memory, &adjacent), Some(high));
        }
    }

    #[test]
    fn four_way_winner_stream() {
        let _guard = DeterministicFpGuard::enter();
        compare(10_000, World::new(Inputs::Generated(0), ORDER), 2, false);
    }
}
