# Bounded parking and pattern candidates

## Exact one parking

`StrictRelevant` retains the existing structural construction scope. `ExactOneParking`
adds all lanes with exactly one setup piece omitted from the structural multiset;
the zero-parking lanes remain active. `LivePreview` defaults to strict scope;
`ReviewBalanced` and `ReviewDeep` default to exact one parking. Parking never changes
the seven-piece maximum (including terminal T), the real NEXT/HOLD sequence, movement
rules, spin rules, intermediate-clear prohibition, or final parity ranking.

Goal geometry is generated for the reduced structural multiset and its envelope.
The compressed plan is only a multiset carrier: its synthetic turn/hold metadata is
never accepted as gameplay evidence. Compatible **original** piece-flow plans are
retained for ordered verification. Every possible removed piece kind has a lane;
same-kind exchange is handled by geometric template assignment, not fixed turn IDs.

`ParkingConstructionCursor` advances the original plan turn by turn. At a setup turn
it can consume an unused matching structural template or park a matching leftover
piece at a lock returned by the shared exact reachability enumerator. Exact one
parking enumerates all such locks in the full 10x40 board. It does **not** discard
locks because of height, holes, construction-envelope bounds, beam score or cosmetic
preference. It rejects collisions with existing/selected pieces, any remaining
structural template, terminal required-empty cells, and intermediate full rows.

Each completed fixed geometry set is sent to `OrderedConstructionVerifier` again,
using the complete original plan and concrete parking templates. This final pass
proves every ordered lock, legal final rotation, profile-derived T-spin, actual
cleared rows and after-board. Only then does the common ordered parity evaluator
rank the candidate. Template occurrence IDs identify geometry, not turn numbers;
parking IDs remain attached to their geometry even when identical kinds exchange
placement order. `OrderedPlacementStep.IsParking` records that proof metadata and
does not participate in `GameplayPathKey` or `ParityRank`.

The parking cursor retains explicit frames, choice indices, fixed-set dedup and an
outbox across slice boundaries. Cancellation does not publish half-verified output.
Parking states and final verifier calls count against the same cumulative session
allowances; their frontier/outbox memory is charged to retained-payload estimates.
The special strict `MaxResults=1` verification drain cannot bypass parking state
limits. Metrics separately report attempted/accepted parking locks, visited states,
beam prunes, exact verifier calls and generated verified paths.

`CompleteInScope` for exact one parking requires every strict and one-parking lane
in the known piece-flow scope to exhaust. A limit or unknown queue never becomes
an exhaustive claim. Candidate pool quotas may omit inferior stored routes but do
not erase a verified route's independent legality or manufacture a best/Top-5 proof.

## Optional two-parking generator

`HeuristicTwoParking` also retains the strict and exact-one lanes. Its two-parking
lane uses a deterministic diversity beam with configurable width, per-first-move
quota and seed (`ParkingSearchOptions`). Height, surface bumpiness, new holes and
goal interference guide candidate generation only. Every output still undergoes
the exact ordered proof above. Provenance carries `HeuristicTwoParking`, policy
and seed; beam pruning and provisional status are explicit metrics.

The bounded beam is applied at each retained cursor frame, grouped by the complete
actual first-move key (including HOLD, rotation, X and Y). A prefix retains that key
for its later parking choices. This is a local diversity beam, not a global
breadth-first layer beam; its width is not a claim about all prefixes at a depth.

Exhausting this portfolio does **not** certify the omitted beam branches. The
session reports a resource-limited, unproved scope instead of `CompleteInScope`,
`CertifiedBest` or `CertifiedTopK`. The initial 24-wide / 4-per-first-move beam is an
operational bound, not a measured optimal setting; final corpus tuning is reported
with the benchmark evidence.

## Relevance option and rerooting

`RequireConstructionRelevance` is now wired to default one-shot and persistent
structural DFS, shared families, MITM, ordered verification and rerooted suffixes.
`false` skips both structural and exact-ordered removal/minimality passes. The declared structural generator still uses its
core/connectivity/static-support/envelope model: this switch is **not** a request
to enumerate arbitrary disconnected extra pieces. Explicit parking policies are
the supported way to add bounded nonstructural pieces. With relevance enabled,
only designated parking geometry is exempt from removal; other templates must
remain necessary while parking geometry is held fixed.

Ordered-call metrics count attempted invocations, including a call interrupted by
cancellation. Resuming that atomic proof is another real invocation and consumes
another allowance; no completed-proof counter is fabricated for the interrupted call.

An authoritative parked first lock can match the same verified-prefix trie as a
structural first lock. Consumed steps disappear from the successor's depth, first
move and parking metadata. Remaining structural templates alone are checked
against the new envelope/core; parking geometry is revalidated on the full board.
The original planned corner alternative is preserved, so a parked corner is not
retroactively declared mandatory structure. Unsupported suffix geometry falls back
to fresh search; no old-root candidate is copied without proof. See
[the full-state reroot contract](TSPIN_SEARCH_REROOT.md).

## Pattern database

The offline database and its independently exact runtime adapter are introduced in
Phase I. Parking support by itself does not claim that a production database exists.

## Phase H verification

Search Release tests cover same-kind geometry IDs in both orders; every scripted
legal parking lock including holes/out-of-envelope cells; forbidden-cell, future
template and intermediate-clear rejection; missing-multiset validation; HOLD
actions; one-shot/sliced/cancelled output equivalence; beam diversity/provisional
status; and real Core one- and two-parking paths. Synthetic movement/spin test
doubles are used only for isolated boundary contracts, not real-candidate evidence.

Real session tests confirm the strict route set remains a subset of exact-one
parking, a parked lock reroots to an independently reverified terminal, and relaxed
relevance produces additional legal paths through both persistent and legacy exact
entry points. Structural true/false tests compare legacy DFS, resumable DFS, shared
families and MITM. Desktop and Realtime suites pass; the Phase H physical run's four
change-to-publication measurements were 44.48 / 33.83 / 28.42 / 56.42 ms. This sample
does not erase the intermittent physical-capture SLO risk recorded in Phase G.
