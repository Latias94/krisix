use crate::{beam::*, model::*, tree::*};
use alloc::vec::Vec;

fn reserve<T>(n: usize, init: impl FnMut() -> T) -> Result<Vec<T>, SearchError> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| SearchError::CapacityExceeded)?;
    v.resize_with(n, init);
    Ok(v)
}

macro_rules! engine {
    ($name:ident,$buffers:ident,$requirements:ident,$metadata:ident,$entry:ty,$search:ident) => {
        #[doc=concat!("Preallocated storage for [",stringify!($search),"].")]
        #[derive(Debug)]
        pub struct $name<M: TacticalSearchModel> {
            budget: SearchBudget,
            states: Vec<M::State>,
            $metadata: Vec<$entry>,
            actions: Vec<RankedAction<M::Action>>,
            outcomes: Vec<ChanceOutcome<M::ChanceKey>>,
            paths: Vec<PvStep<M::Action>>,
            breakdowns: Vec<ChanceBreakdown<M::ChanceKey>>,
        }
        impl<M: TacticalSearchModel> $name<M> {
            /// Reserve once for a fixed budget. Supply a fresh-state factory and
            /// placeholder values for initialized action and outcome storage.
            pub fn new(
                budget: SearchBudget,
                chance_width: usize,
                state: impl FnMut() -> M::State,
                action: M::Action,
                key: M::ChanceKey,
            ) -> Result<Self, SearchError> {
                let r = $requirements::new(budget, chance_width)?;
                Ok(Self {
                    budget,
                    states: reserve(r.states, state)?,
                    $metadata: reserve(r.$metadata, Default::default)?,
                    actions: reserve(r.actions, || RankedAction {
                        action,
                        prior: SearchScore::ZERO,
                    })?,
                    outcomes: reserve(r.outcomes, || ChanceOutcome { key, weight: 0 })?,
                    paths: reserve(r.paths, || PvStep {
                        action,
                        step_kind: StepKind::Terminal,
                        resulting_score: SearchScore::ZERO,
                    })?,
                    breakdowns: reserve(r.breakdowns, || ChanceBreakdown {
                        key,
                        weight: 0,
                        total_weight: 0,
                        branch_score: SearchScore::ZERO,
                    })?,
                })
            }
            /// Borrow the initialized storage for the slice-based API.
            pub fn buffers(&mut self) -> $buffers<'_, M> {
                $buffers {
                    states: &mut self.states,
                    $metadata: &mut self.$metadata,
                    actions: &mut self.actions,
                    outcomes: &mut self.outcomes,
                    paths: &mut self.paths,
                    breakdowns: &mut self.breakdowns,
                }
            }
            /// Search with the construction budget, reusing all storage.
            pub fn search(
                &mut self,
                model: &M,
                root: &M::State,
                pv: &mut PvLine<'_, M::Action, M::ChanceKey>,
            ) -> Result<SearchResult<M::Action>, SearchError> {
                $search(model, root, self.budget, &mut self.buffers(), pv)
            }
        }
    };
}
engine!(
    TreeSearchEngine,
    TreeSearchBuffers,
    TreeSearchRequirements,
    frames,
    TreeFrame,
    tree_search_into
);
engine!(
    BeamSearchEngine,
    BeamSearchBuffers,
    BeamSearchRequirements,
    entries,
    BeamEntry,
    beam_search_into
);

impl<M: TacticalSearchModel> TreeSearchEngine<M> {
    /// Run [tree_search_with_tt_into] with the construction budget and a borrowed table.
    pub fn search_with_tt<K: Copy + Eq>(
        &mut self,
        model: &M,
        root: &M::State,
        root_kind: StepKind,
        key_fn: impl Fn(&M::State) -> Option<(K, u64)>,
        tt: &mut [crate::TtEntry<K>],
        pv: &mut PvLine<'_, M::Action, M::ChanceKey>,
    ) -> Result<SearchResult<M::Action>, SearchError> {
        tree_search_with_tt_into(
            model,
            root,
            root_kind,
            self.budget,
            key_fn,
            tt,
            &mut self.buffers(),
            pv,
        )
    }
}
