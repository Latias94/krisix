#![no_std]
#![forbid(unsafe_code)]
#![cfg_attr(docsrs, feature(doc_cfg))]
//! Deterministic tactical search over a host's frozen state. Use [tree_search_into]
//! for adversarial or stochastic play and [beam_search_into] for same-actor combos.
//! Both reuse caller storage. The `alloc` engines reserve it once at construction.
//!
//! ```
//! use krisix_search::prelude::*;
//! struct Turn;
//! impl TacticalSearchModel for Turn {
//!     type State = u8;
//!     type Action = u8;
//!     type ChanceKey = ();
//!     fn generate_actions(&self, _: &u8, _: u8, out: &mut [RankedAction<u8>])
//!         -> Result<usize, SearchError> {
//!         out[0].action = 3;
//!         out[1].action = 7;
//!         for candidate in &mut out[..2] { candidate.prior = SearchScore::ZERO; }
//!         Ok(2)
//!     }
//!     fn apply_action(&self, state: &u8, action: u8, next: &mut u8)
//!         -> Result<StepKind, SearchError> {
//!         *next = state + action;
//!         Ok(StepKind::Terminal)
//!     }
//!     fn evaluate(&self, state: &u8) -> SearchScore { SearchScore(i64::from(*state)) }
//! }
//! let budget = SearchBudget { max_depth: 1, max_actions_per_node: 2, max_nodes: 3,
//!     max_chance_expansions: 0, beam_width: 1 };
//! let mut scratch = TreeSearchBuffers::<Turn> {
//!     states: &mut [0], frames: &mut [TreeFrame::default(); 2],
//!     actions: &mut [RankedAction::default(); 2], outcomes: &mut [],
//!     paths: &mut [PvStep::default()], breakdowns: &mut [],
//! };
//! let result = tree_search_into(&Turn, &1, budget, &mut scratch, &mut PvLine::default())?;
//! assert_eq!((result.best_action, result.best_score), (Some(7), SearchScore(8)));
//! # Ok::<(), SearchError>(())
//! ```

#[cfg(feature = "alloc")]
extern crate alloc;

mod beam;
mod model;
#[cfg(feature = "alloc")]
mod owned;
mod seed;
mod tree;
mod tt;

pub use beam::*;
pub use model::*;
#[cfg(feature = "alloc")]
pub use owned::*;
pub use seed::*;
pub use tree::*;
pub use tt::*;

/// Search interfaces, storage and diagnostics.
pub mod prelude {
    #[cfg(feature = "alloc")]
    pub use crate::owned::*;
    pub use crate::{beam::*, model::*, seed::*, tree::*, tt::*};
}

#[cfg(test)]
mod tests;
