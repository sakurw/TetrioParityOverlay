# Structural sharing and exact solver selection

## Phase F: shared geometry, independent ordered proof

`TSpinGoalGeometry` contains only terminal geometry, the construction envelope, setup
piece multiset and structural bounds. `GoalPlanBinding` attaches every compatible
NEXT/HOLD plan. The old `TSpinGoal` API remains an adapter for legacy callers.

Discovery groups plans by the complete seven-kind multiset before goal enumeration.
Each shared structural construction is rebound to the occurrence identities of **each**
compatible plan, then passed through the existing ordered SRS+/spin/after-board verifier.
The gameplay-path key still removes duplicate proofs. Sharing never treats different
NEXT orders as interchangeable movement proofs.

Adjacent corner alternatives with equal terminal pose, target row mask, line-required
mask, required-empty mask, multiset, envelope and bounds use one resumable line-fill
stack. Each partial feeds the separate roof alternatives. The outbox retains both its
geometry binding and construction across result/state/time yields. Full structural
keys additionally include required occupancy, corner/core masks and policy; hidden
rows and all scalar values are compared even under a hash collision.

## Placement catalog and indexed MRV

An immutable base entry depends on the full 10x40 board, piece and envelope only.
Required-empty and full-row checks are applied by each goal-local filtered view;
added occupancy is filtered at each search frame. The base provides piece, covering
cell, touching cell, row-contribution signature and support-footprint indexes. The
indexes preserve canonical placement ordering, including rotation-alias diagnostics.

The session owns a byte-bounded LRU. Its byte allowance follows the reachability-cache
allowance for the selected profile. Entries are admitted only after complete creation
and a cancellation barrier. Zero/oversized admission bypasses caching; eviction causes
recomputation, not a negative result or a lost proof frontier. Successor sessions may
retain the cache but only an exactly matching board/piece/envelope can hit an entry.
Local views charge the base they retain as well, conservatively double-counting an
entry when it is also held by the cache. This is a retained-payload estimate, not RSS.

The shared line-fill solver uses covering-cell indexes for MRV. Roof MRV compares
mandatory missing-cell domains, remaining-kind domains and the dependency frontier.
A forced missing-cell or kind placement need not already touch the current frontier:
another remaining piece may be its bridge. Requiring both would incorrectly remove
valid constructions. Completed sets still undergo exact connectivity, support order
and redundancy checks. The final-one-piece support pruning remains enabled.

Hot cursor state keys encode each tetromino as kind plus four sorted 9-bit cell indices,
and a setup set as six sorted fixed-width values. This is a collision-free geometric
encoding, not a hash. Public stable string keys remain available for compatibility.

## Evidence and remaining solver stage

Phase F passes 157 Search checks plus Realtime and Desktop Release suites. New tests
compare structural and ordered result sets for reordered multisets, shared versus
independent corner alternatives, state quanta 1 through 7, pre-cancellation, exact-key
hash collisions, 24 seeded constrained fixtures, LRU eviction and all five indexes
against brute force. Existing N1/N2 legacy-first-move/rank/path-count regressions pass.

Counters distinguish geometry families, avoided repeated plan solves, actual shared
line-fill partial deliveries, and catalog hit/miss/eviction/retained bytes. These prove
that shared work is exercised; they do not by themselves establish a speedup. Timed
expanded-corpus comparison and default tuning are performed in Phase K.

The exact 4–6 setup-piece meet-in-the-middle solver is the next implementation stage.
