# Deterministic supplementary discovery

`EnableHeuristicPortfolio` adds an optional bounded restart generator. It is off by
default. It does not replace exact goal-directed DFS/MITM, exact one-parking, or the
pattern lane, and it does not change gameplay legality, ranking or displayed Top 5.

## What is randomized, and what is proved

The stable seed includes every bit of the 10x40 root board, actual current/NEXT/HOLD
state, movement/spin semantics (including actual kick tables and spawn), search
scope/options, and an explicit `SeedSalt`. The deterministic integer hash and
culture-invariant encodings do not depend on runtime `GetHashCode`, process salt or
provider object addresses. Seed collisions are harmless for correctness: a seed is
only an ordering hint, never a state identity, cache key or reuse certificate.

For every selected depth, real piece-flow plans are ordered by seed; a bounded number
are retained. Depth/clear/plan lanes round-robin through progressive goal enumeration.
Each fixed-length lookahead window retains a bounded reservoir ordered by missing
required cells, compactness, and a seed/goal/restart ticket with an exact-key tie
break. Selected goals start independent shared-catalog structural cursors. Restart
windows advance through the enumeration rather than repeatedly retrying its first
goal. This is deterministic goal-order diversification, not an exhaustive reverse
search or a guarantee that the selected goals are the best.

The generator searches the strict structural subspace even if the surrounding
session permits parking. It respects the request's removal/relevance option while
retaining the usual core, connectivity, static support and envelope constraints.
Every structural result uses the shared `OrderedConstructionVerifier` with its
original actual NEXT/HOLD plan. That verifier proves ordered reachable locks,
no intermediate clears, final SRS rotation, T-spin rules and actual after-board;
the common parity evaluator then produces its rank.

`GameplayPathKey` is entered into the same session ledger as exact and DB candidates.
A duplicate adds provenance to an existing retained path and does not repeat parity
evaluation, increment the distinct gameplay count or fire a new-path callback.
Provenance records `HeuristicPortfolio`, strict construction policy, root seed and
restart-window index. Heuristic source metadata is not part of physical path identity.

## Slice and resource boundaries

The generator retains lane enumeration, sampling windows, ready goals, structural
frontiers and pending exact proofs across slices. A slice's time/state/result limit
only yields; it cannot be mistaken for a per-frontier restart cap. Reaching a selected
goal's own configured state/result/ordered cap explicitly abandons that heuristic
frontier. The metrics distinguish omitted plans/goals, reservoir replacements,
window and frontier counts, abandoned frontiers/candidates, states, verifier calls,
exact outputs, duplicates and new gameplay paths. Full string lengths and retained
frontier payloads enter the memory estimate; shared caches are owned/accounted by
the session.

The defaults are operational bounds, not claimed optimal parameters:

| Setting | Default |
| --- | ---: |
| plans per depth | 4 |
| restart/lookahead windows per depth/clear/plan lane | 4 |
| goal-enumeration steps per window | 64 |
| reservoir / selected goals per window | 8 / 2 |
| simultaneously active structural frontiers | 8 |
| structural states / results per selected goal | 512 / 8 |
| ordered verifications per selected goal | 8 |
| structural frontier state quantum | 64 |
| seed salt | 0 |

The API's `*PerRestart` limits apply to each selected goal's structural frontier;
two selected goals may share a restart-window provenance index. All generated work
also counts against the session's cumulative CPU/state/ordered/estimated-memory
ceilings. Cancellation ends the active context, as for other session generators;
it does not authorize publication from the cancelled root.

With any auxiliary generator active, the session uses persistent round robin:
exact work gets at most 20ms / 512 states / 8 results / 8 verifier calls per turn;
DB and heuristic work each get at most 5ms / 64 states / 4 results / 2 verifier calls.
Every turn is further limited by remaining slice and cumulative allowances. The next
generator index survives yield, so even one-state slices visit all enabled lanes.
Individual exact-verification/catalog atoms may still exceed a time quantum. With
all auxiliary lanes absent/exhausted, the original unsplit exact Advance is retained.
`GeneratorSchedule` reports actual generator turns and work; `Generators` separately
reports depth/clear/backend work. A schedule entry labelled DFS owns the exact lane;
its actual DFS-versus-MITM backend is reported in backend metrics, not guessed.

The DB lane's result quantum counts matched structural embeddings, not only newly
discovered gameplay paths. Duplicate DB proofs therefore cannot consume arbitrarily
many structural matches while reporting zero results to the scheduler.

## Coverage and verification evidence

`HeuristicPortfolioMetrics.IsProvisional` is always true. Operational exhaustion
or a high-quality/large candidate pool never certifies unvisited branches. The
independent exact search continues after the heuristic lane exhausts. If all exact
work really exhausts the complete declared strict scope, the session may still
report `CompleteInScope` on that independent proof: this strict-subspace helper
does not invalidate it. Two-parking beam policy retains its separate unproved-scope
restriction. The exact one-shot certificate API remains unchanged.

All 206 Search checks pass. New checks prove stable seed identity and differences,
nonempty exact-output and work-counter equality under arbitrary state/result/ordered
slicing, real Core L-then-held-T candidates, explicit resource loss, shared gameplay
dedup, one-state generator fairness, cumulative limits, and independent exact-scope
completion. Desktop and Realtime Release suites pass. The physical Realtime sample
was 29.38 / 46.45 / 93.06 / 25.89ms change-to-publication; earlier intermittent SLO
failures are not erased by this successful sample.

Logs: `artifacts/benchmarks/persistent-phase-j-search-nonempty.log`,
`persistent-phase-j-desktop-tests.log`, and `persistent-phase-j-realtime-tests.log`.
The final expanded benchmark leaves this feature OFF by default. In held-t it
finds a depth-7 path, but retains 23 paths versus 29 exact-only and peaks at about
164 versus 100 MiB estimated resident payload. In deep-six-tsd it records 41 new
ledger paths but retains 37 versus 40, with 126 versus 67 MiB estimated peak.
These bounded-time results vary across runs and do not establish a universal gain.
See [the complete ablation and raw evidence](TSPIN_ANYTIME_FINAL_BENCHMARKS.md).
Implementation and exact candidate legality are not evidence of improved coverage
or performance; enabling the feature does not weaken the exact verification gate.
