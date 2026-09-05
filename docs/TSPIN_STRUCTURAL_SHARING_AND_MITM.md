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
expanded-corpus comparison and final default tuning are recorded in the Phase K section below.

## Phase G: exact meet-in-the-middle

`MeetInTheMiddleStructuralCursor` splits the sorted setup multiset into 2+2, 2+3
or 3+3 for four, five or six setup pieces. Smaller explicit MITM calls are also
supported for differential testing. Each side has an explicit combination stack;
equal-kind geometries are canonicalized within and across the split. Half records
contain exact added occupancy, required coverage, touch/support footprints and
compact placement sets. Root overlap, required-empty occupation and intermediate
full rows are rejected during enumeration.

An indexed join first chooses the smallest right-half bucket covering a missing
required cell, then checks the full masks and canonical split. Every accepted join
must reproduce an actual legacy line-fill MRV prefix, including the minimum line-fill
and maximum roof counts. It then passes the common full connectivity, static support,
full-row and relevance validator. Ordered SRS+/spin/direct-parity verification is
still required before any candidate is published; a structural half or join is never
a playable-candidate certificate.

Both half generation and index construction count against the structural state
quantum, as do join preparation/evaluation. The half tables, next join indices and
pending result outbox survive yields. No half/frontier is silently evicted. Half
payload estimates charge 4 KiB per record, with catalog, index, frontier and output
overheads additionally counted by the session's resident ceiling.

The planner uses shared catalog cardinalities to estimate the unpruned half storage.
Four through six setup pieces select MITM when the halves fit the per-frontier
allowance (one quarter of the configured session resident ceiling). A forced or empty
required-cell domain, a larger half estimate, or `EnableMitm=false` chooses indexed
DFS. Zero through three setup pieces use shared line-fill/roof DFS. This is an exact
backend choice, not scope pruning; the selector can conservatively overestimate cost.
Phase K sets `EnableMitm=false` by default; explicit enabling retains this exact selector.

Actual backend metrics include half counts, join attempts and accepted joins, plus
separate (depth, clear count, generator) advances, states, structural results, ordered
attempts and newly verified paths. Scheduler bucket counters identify the owning lane;
the separate generator counters identify the backend actually used. Repeated gameplay
paths only add provenance evidence and never multiply their counts or alter ranking.

Verification adds independent-oracle equality for setup 0–2, positive legacy-DFS
equality for setup 3–6, eight seeded constrained fixtures, state quanta 1–17 and random
result quanta, cancellation before work and immediately after an accepted join,
adapter/binding/provenance checks, and forced-domain/memory planner fallback checks.
All 167 Search checks and Desktop Release checks pass. Realtime functional and physical
capture checks pass in the final isolated diagnostic run (four change-to-publish values:
40.71 / 35.17 / 67.10 / 94.22 ms; final capture-to-publish 48.77 ms, board 66.66 ms).
Two earlier runs exceeded the unchanged 100 ms physical bound at 100.64 and 110.83 ms.
Those failures remain in `persistent-phase-g-realtime-tests.log` and
`persistent-phase-g-realtime-isolated-1.log`; the passing run is
`persistent-phase-g-realtime-diagnostic.log`, all under `artifacts/benchmarks`.

This is an observed intermittent physical-capture SLO, **not a claimed latency fix**.
The test starts its clock before WPF drawing, then includes the 60 fps GDI cadence,
capture and any previous-frame board recognition before the next NEXT publication.
The search workers are disposed/awaited before this physical test. Production capture,
recognition and the 100 ms assertion were not changed; only failure diagnostics were
expanded. Final validation keeps the same SLO and reports any recurrence.

## Phase K: measured operational choice

MITM remains implemented and exact, but is OFF by default. The runtime ablation
selected zero MITM families, so it cannot establish a solver speedup. A separate
positive forced-MITM microbenchmark compares complete constrained O-setup sets
against DFS (one structural solution each, 2 warm-ups and 10 samples).
For 4/5/6 setups the DFS/MITM median times were 0.40/2.43, 0.66/5.90 and
1.57/10.97ms; MITM also allocated more memory. These are structural, not full-game,
measurements. See [the complete table and raw](TSPIN_ANYTIME_FINAL_BENCHMARKS.md).

Sharing is exercised in actual runtime searches: deep-six-tsd at 2s had median
129 exact cursors created, 438 actual resume calls, and 1973 repeated plan solves
avoided. A counter is evidence of reuse, not a causal end-to-end speedup estimate.
The final Realtime run passed the unchanged physical SLO; the earlier intermittent
failures above remain a known risk.
