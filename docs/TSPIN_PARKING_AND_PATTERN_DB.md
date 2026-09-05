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

Phase I adds the [offline generator](../tools/TetrioParity.PatternDb.Generator/README.md),
versioned binary codec, normalized templates, an immutable multiset/rule index and
the optional `PatternCandidateWork` runtime lane. `EnablePatternDatabase` is a
feature flag; `PatternDatabasePath=null` selects the embedded deterministic **test**
pack. A missing, stale, corrupt, oversized or unsupported pack produces a diagnostic
and leaves exact goal-directed discovery active.

The runtime enumerates in-bounds translations and both prepared reflections, checks
required support, added-cell collisions and required-empty cells, then binds every
compatible **actual** NEXT/HOLD plan. It rebuilds the full-width clear goal and
structural relevance on the current board. The shared ordered verifier re-proves
spawn reachability, every setup lock, legal final SRS rotation, spin classification,
actual clears and the after-board. The normal direct parity evaluator and global
gameplay-path ledger handle the result. Stored terminal witnesses, support order,
classification and `PatternScopeComplete` are discovery evidence, never permission
to skip any of those checks. Pattern provenance uses the original DB PatternId,
including when a reflected template supplied the geometry.

Normalization translates the local mechanism, canonicalizes equivalent non-T masks
and same-kind occurrence labels, and chooses a deterministic reflected identity
(J/L and S/Z swap). All source T final-rotation witnesses are retained. Support-order
edges refer only to contacts already present in the verified setup order; future
interlocking geometry cannot invent a cyclic dependency. Floor provenance is
conservative: a floor-origin window stays at Y=0, and an elevated window is not
translated onto the floor. Runtime verification still remains mandatory after any
translation or reflection.

The checked-in 2,741-byte pack contains 30 normalized templates: 28 single-clear,
one TSD and one TST; six use only terminal T and 24 have one setup piece. Its complete
scope is exactly four named seed boards, all selected terminal goals, all setup
multisets and distinct no-HOLD orders with at most two total pieces, strict policy,
the declared rules and a 10x8 local window. It is **not** a production seven-piece
database or a proof covering arbitrary root boards. The CLI supports up to seven
pieces, explicit input boards, clear/orientation/window/rule/policy selection and
state/time/ordered/result/estimated-memory limits. A limit marks the offline scope
incomplete; two-parking generation is always provisional.

## Phase I verification and measured ablation

All 197 Search checks pass, including regenerated-vs-embedded byte equality,
version/hash/length/collection/UTF-8/Brotli rejection, reflection/translation,
same-kind and non-T alias normalization, actual HOLD binding, mask filters, and
agreement with fresh exact path keys. A matching local template with a newly blocked
spawn is rejected by the real verifier. A complete offline pack cannot certify an
unfinished runtime scope. Desktop and Realtime suites pass; this physical run's four
change-to-publication measurements were 32.68 / 32.18 / 47.43 / 86.20 ms. Earlier
intermittent physical SLO failures remain documented; this run does not prove them fixed.

The DB-off/on ablation used the same Release build and Windows Balanced power plan,
one warm-up and three retained trials per variant. Both variants used strict MaxN=7
sessions, identical 10ms observation quanta and cumulative resource allowances.
The following are retained verified-path counts, not counts of all possible solutions:

| Seed | 100ms off / on, range of 3 | 2s off / on, range of 3 | 2s allocation off / on, median MiB |
| --- | --- | --- | --- |
| ready TSS | 1 / 1 | 1 / 1 | 1274.8 / 1320.9 |
| ready TSD | 4 / 4 | 4 / 4 | 1056.0 / 1045.4 |
| ready TST kick | 2 / 2 | 2 / 2 | 1136.5 / 1160.6 |
| one-setup fixed well | 1–3 / 1–3 | 29 / 29 | 1514.0 / 1511.8 |

DB provenance contributed seven new-to-ledger paths in each two-second fixed-well
trial, but this tiny corpus did not increase the final retained set; immediate TSD
and TST were already found by the exact current-T path. First-publication medians
were lower with the DB lane, but that lane also changes slice scheduling, so this
is not evidence that DB lookup accelerated the same-current verifier. Allocations
are cumulative transient allocation, not retained memory. The shared process-lifetime
peak working set was 128,589,824 bytes. No universal speedup is claimed, and the
feature remains disabled by default; the wider Phase K corpus retained that choice.

Reproduce with `dotnet run --project benchmarks/TetrioParity.Search.Benchmarks -c Release -- --pattern-database --samples 3 --warmup 1 --source-revision 98c89c1+phase-i-v1 --output artifacts/benchmarks/persistent-phase-i-pattern-ablation.json --no-stdout`.
The raw JSON preserves all 100/500/1000/2000ms checkpoints, exact rank vectors,
actual elapsed times, first-result upper bounds, allocations, states, ordered calls,
pattern metrics, generator work and assembly checksum. Generation receipt:
`artifacts/benchmarks/persistent-phase-i-embedded-generation-final.json`. Test logs:
`persistent-phase-i-search-final.log`, `persistent-phase-i-desktop-final.log` and
`persistent-phase-i-realtime-tests.log` in the same artifacts directory. Initial
generation and failed-test logs are retained alongside the successful evidence.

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

## Phase K: expanded Core-verified fixtures and defaults

The expanded corpus contains independently Core-verified N2/N5/N6 TSD and N2/N7
kicked TST witnesses. TSD witnesses also pass strict structural relevance. The
TST witnesses are physically legal, but their O overhang is `RedundantPlacement`
under the legacy strict geometry rule. Their discovery with ExactOneParking is
therefore reported as a scope extension, not as strict-scope completeness.

Final ReviewBalanced discovers seven TST paths in rare-tst and one N7 TST plus
41 TSD in deep-seven-tst before its state ceiling; ReviewDeep retains one N7 TST
plus 45 TSD at 2s. LivePreview uses strict policy and does not find those TSTs.
Explicit one-parking and two-parking runs retain seven and 39 TSD paths respectively;
both are resource limited, and the two-parking beam is never a completeness proof.

DB-on contributes seven new-to-ledger held-t paths and raises its 2s retained
median from 29 to 30 in the final ablation, but does not improve deep-six-tsd.
The pack remains optional and OFF by default; exact runtime verification remains
mandatory. See [the final measurements, scope notes and commands](TSPIN_ANYTIME_FINAL_BENCHMARKS.md).
