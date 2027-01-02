# krisix-search

Deterministic lookahead for host-owned tactical simulations. The crate depends
only on `krisix` and `verim`. The default build uses `no_std` and caller-provided
slices. Search is iterative and clock independent.

Run the two-action tactical example from the workspace root.

```sh
cargo run -p krisix-search --features std --example tactical_2ap_search
```

The greedy slash earns 40 now. Two slashes earn 80. Pouring oil earns only 5,
but the following arrow adds 120 on three of four outcomes by weight. The line
scores 95. An exposed flank reaches 150 before the opponent's 100-point counter.

## Integration

1. Implement `TacticalSearchModel` over a frozen root. Always evaluate from the
   root player's perspective. Write each successor into the provided state slot.
   Fallible callbacks must report insufficient capacity. Keep callbacks allocation
   free and scope a `DeterministicFpGuard` on every thread doing float work.
2. Choose a `SearchBudget` and a separate maximum number of outcomes per roll.
   Size initialized scratch slices using `TreeSearchRequirements::new` or
   `BeamSearchRequirements::new`. With `alloc`, the corresponding engine's `new`
   takes the budget, outcome capacity, state factory, placeholder action and
   placeholder chance key. Reuse `search` or borrow `buffers()` for the slice API.
3. Pass `PvLine::new` with writable step and outcome slices, or `PvLine::default()`
   for no diagnostics. Output truncation affects only the reported prefixes.
4. Read `status` before using the result. A missing action returns the root
   evaluation. The host decides whether to accept an incomplete search.

To seed decisions from IAUS, pass a scored-candidate slice of length K (1 to 16)
to `seed_actions_from_iaus_into`. Supply setup moves separately. Reserve room for
all distinct pairs, including setups. The helper retains the highest fixed-point
prior per full action and target and never reapplies the K cutoff after merging.

For allied turns, use `ActorAction<(ActionId, TargetKey)>` as the model's action.
Call `seed_actor_actions_from_iaus_into` once per unit on successive output slices.
The actor participates in ordering and deduplication, so two units can attack
the same target. Return `ContinueActor` between allied plies. Each PV step then
identifies the acting unit without adding fields to other models' actions.

## Optional transposition table

Pass `[TtEntry::EMPTY; 256]` by mutable reference to `tree_search_with_tt_into`
or `TreeSearchEngine::search_with_tt`. Any nonzero power-of-two length works.
The table is cleared on every call. Use `ContinueActor` for a maximizing root
or `OpponentReply` for a minimizing root. The pure key callback returns
`Some((full_state_key, hash))` or `None` to bypass caching. Include everything
that affects future play in the key. The hash only chooses a slot. Lookup
also checks the player and remaining depth.

Only completed decisions without a truncated horizon are stored. A hit can
skip a losing or tied alternative after an incumbent is known. Chance outcomes
always resolve in full. To preserve budget boundaries, a cutoff also requires
that the current window would visit the same descendants and their logical
cost fits. The search charges that cost while `nodes` and `chance_expansions`
count actual visits. See `result.tt_stats` for probes, hits, cutoffs and stores.

## Search semantics

- A ply is one action. The root, each action and each resolved outcome cost one
  node apiece. Outcomes also consume the global chance budget. An exhausted
  node or outcome budget stops search and discards unfinished work. Reaching a
  nonterminal depth horizon uses the host evaluation and marks the result
  `Incomplete`. Exhausting a limit exactly on the final required transition is
  complete. Insufficient storage returns `SearchError::CapacityExceeded`.
- Tree search maximizes at the root and after `ContinueActor` and minimizes after
  `OpponentReply`. Higher priors expand first, with ascending action identity
  breaking ties. Equal scores retain the first action. A chance action uses the
  original state and action for both callbacks. Combine simultaneous random
  draws into one unique key per joint outcome. Every branch starts with a fresh
  alpha-beta window. Multiple actions along the same path may involve chance.
- Scores are signed i64 units. Float conversion flushes binary32 subnormals,
  multiplies by the scale, floors and saturates. A distribution requires positive
  u32 weights and a checked u64 total. Expected value is the i128 weighted sum
  divided by the total, rounded toward negative infinity at each roll.
- The principal variation reports backed-up scores. It follows the greatest
  outcome key for a deterministic continuation. The first roll on the line has
  a separate breakdown in ascending key order with complete branch values.
- Beam search retains the highest evaluated continuing states at each ply. Ties
  use the lexicographically smallest full action sequence. Finished lines compete
  separately. Dropping a continuation for width marks the result `Incomplete`.
  Chance ends a line at the exact expected evaluation of all immediate outcomes.
  Use tree search for contingent replies or further play after chance. A direct
  `OpponentReply` is invalid in beam search.

Licensed under MIT OR Apache-2.0.
