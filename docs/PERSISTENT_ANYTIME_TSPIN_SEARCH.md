# Persistent anytime T-Spin search

## Phase A: measured baseline and compatibility (2026-09-06)

Reference revision: `23a87c6d31424aebb1bfcd22bbe6164309e0dc04`.
The user-supplied phase specification is in `tetrio-parity-tspin-db/` (kept as supplied).
This phase adds objective, coverage and generator provenance contracts without changing
the one-shot facade or its legacy stopping behavior. CandidateDiscovery activation is
Phase B. `FullyVerified` describes an ordered/SRS/spin/simulation-verified candidate;
it does **not** certify search coverage. Generator provenance never enters the rank.

Release baseline: all 10 console test projects passed (247 top-level PASS records).
The benchmark used the existing three scenes, total pieces 1 through 7, 10 timed samples
per scene/depth, two warmups, 100 ms, 1,500 structural states, 40 results, and 100 memo entries.
Same machine/runtime: Windows x64, .NET SDK 9.0.312 / runtime 9.0.14, 32 logical processors.

| Measurement | Baseline |
| --- | ---: |
| Timed samples | 210 |
| Elapsed p50 / p95 / p99 (ms) | 25.318 / 105.209 / 109.758 |
| Allocated per sample p50 / p95 (MiB) | 45.904 / 175.098 |
| Process peak working set (MiB) | 69.770 |
| Complete / no reachable T | 40 / 50 |
| State-limited / time-limited | 98 / 22 |
| Sum of distinct first-move counts | 430 |
| Top-5 observations TSM / TSS / TSD / TST | 310 / 60 / 0 / 0 |

The clear-class ratio is for **serialized TopCandidates**, not every discovered path:
TSM 83.784%, TSS 16.216%. Counts include repeated benchmark observations.
N=4/5 reached at most layer 3; N=6/7 reached at most layer 5. The limited corpus cannot
establish TSD/TST recall. Timeout-interrupted layers do not expose complete old metrics:
request-wide state totals are available for 188/210 samples only. No missing value is
treated as zero or as an exact total.

Raw evidence (ignored local artifacts, reproducible with the command below):

- [baseline JSON](../artifacts/benchmarks/persistent-phase-a-baseline.json)
- [baseline test log](../artifacts/benchmarks/persistent-phase-a-tests.log)
- [baseline analysis](../artifacts/benchmarks/persistent-phase-a-analysis.log)
- [Phase A Search test log](../artifacts/benchmarks/persistent-phase-a-search-tests.log)

JSON SHA-256: `13460127D01DE4278AF11A4219365D99E2B9AE193857EBD93BE25ED7D5F4F548`.
Search assembly SHA-256: `B6F9920100E9FCD5408609A8EED83CD55389515139840FF4624FD16F19B8F006`.

```powershell
dotnet run --project benchmarks/TetrioParity.Search.Benchmarks -c Release -- --samples 10 --warmup 2 --timeout-ms 100 --max-states 1500 --max-results 40 --max-memo 100 --source-revision 23a87c6d31424aebb1bfcd22bbe6164309e0dc04 --output artifacts/benchmarks/persistent-phase-a-baseline.json --no-stdout
```

Run the baseline command at the reference revision in a separate worktree to reproduce
old behavior. A later assembly must not be labeled with the baseline source revision.

Phase A tests additionally cover objective transport, all legacy coverage mappings,
non-certification of an empty result, and exact provenance for a real immediate TSD.

## Phase B: discovery and bounded candidate retention

`GoalDirectedSearchRequest.Objective` now defaults to `CandidateDiscovery`. The one-shot
facade still has its explicit request time/state limits; persistence arrives in Phase D.
Discovery does not stop at a best-only certificate or at a count of five. An admissible
strict Top-K frontier proof may still finish it. `CertifiedBest` preserves the legacy
best/tie-subset workflow; `CertifiedTopFive` never stops at one best or at a tied subset;
`ExhaustiveInScope` disables every certificate-based early exit.

`CandidatePool` retains at most 64 verified gameplay paths, six terminals per first move,
and displays five distinct first moves. The current best five representatives are protected
first, followed by clear-class reserves (up to 16 per class), generator representatives,
novel first moves, and remaining ranked paths. TSS/TSM share the single-clear reserve.
All display ranking continues to use the unchanged `ParityRankComparer` and presentation
tie-breaks. Provenance merges do not duplicate gameplay counts or alter ranks.

Coverage labels distinguish `BestFound` (found best, unproven), `HighQualitySet`, exact
best-only proof, exact Top-K proof, and completion of a declared scope. Detail exposes
objective, coverage, verification and generator provenance; Guide keeps raw PT out.

Phase B verification: Search and Desktop Release suites pass, including 64/5/6 bounds,
rare TSD/TST retention, exact/heuristic dedup, best-only non-stop, five-count non-stop and
Top-Five objective behavior. During one run the process terminated with an unhandled
runtime fail-fast at `SearchBitboard.GetRowMask`, before the new pool tests. The complete
log is preserved in `artifacts/benchmarks/persistent-phase-b-search-tests.log`. A diagnostic
run with tiered compilation disabled passed, and a subsequent **default-runtime** run
passed too. This does not establish a root cause; no global/runtime setting was changed.
The final default-runtime recheck is `persistent-phase-b-search-default-recheck.log`.

## Phase C: exact resumable cursors and cross-depth scheduling

The default discovery facade now uses `GoalDirectedDiscoveryWork`. Every reachable
setup depth gets a small first quantum before a second pass; clear classes then receive
smooth weighted-deficit scheduling with base weights TST 5, TSD 3, single 1 and bounded
scarcity/novelty/resume/cost bonuses. Singles retain service. Per-lane quanta start at
128 states, grow to 512 for productive work, and permit 2,048 when near-complete is
explicitly reported. Lanes have a 4 ms scheduling allowance (one atomic operation can
overrun it). This is an initial fairness control, not a measured end-to-end latency claim.

`ExactStructuralSearchCursor` keeps explicit line-fill and scaffold/roof frames,
remaining multisets, selected geometry and choice indices. Only exhausted unsuccessful
line-fill frames enter the dead memo; completed roof work may be reused. A yield never
marks an unfinished frame dead. Memo saturation disables further admission, not work.
An outbox keeps generated-but-undelivered constructions across cancellation races.

Goal generation also has resumable progress markers: long runs of rejected terminal
poses yield without pretending to have found a goal. Structural work, goal generation,
and queued exact ordering survive lane switches. One heavy goal does not finish the
whole request. All publication still crosses the unchanged ordered/SRS/spin/collapse/
direct-parity verifier. Custom-injected legacy explorers and explicit proof/exhaustive
objectives retain the legacy facade, allowing independent regression comparisons.

Verification: setup 0/1/2 and a roof fixture match old DFS, with state quanta 1 through 17,
result quantum 1, deterministic random yields, memo disabled and memo capacity 1.
One-shot and sliced diagnostics/state totals agree (no restart from the root). Tests
cover pre-cancel state invariance and cancellation **after** first result generation,
including outbox recovery without duplication. Real N1/N2 first-move, rank and path-count
sets match strict legacy exhaustive search. A real held-T work portfolio reaches every
available depth through 7 under one-state slices. Untouched lanes are not included in
`LayerMetrics` or `VisitedDepths`; scheduling metadata is not a candidate certificate.

The quota-boundary regression also checks that the first construction produced with
`MaxResults=1` still reaches ordered verification. Pending verification can drain after
the structural generation quota, within the remaining time/ordering allowance. Layer
completion requires **all** its clear-class lanes, including untouched lanes, to finish.
Explicit context cancellation is forwarded into goal lower-bound calculations and ends
that work lifetime; ordinary slice expiry does not cancel its generator or cursors.

## Phase D: persistent sessions and bounded execution

The default realtime coordinator owns one `PersistentTSpinSearchSession` per authoritative
context, and advances it repeatedly. A 100 ms slice is **not** the lifetime of the session.
The candidate pool, goal enumerators, structural stacks, pending exact verification and
reachability cache survive slices. Unchanged board/CURRENT/NEXT/HOLD/rules/options keep
the same session; observation metadata can refresh without restarting it. The explicit
`IGoalDirectedTSpinSearch` injection and one-shot API remain available for legacy callers.

LivePreview, ReviewBalanced and ReviewDeep have independent slice and cumulative limits.
Their initial slice envelope retains the Phase-A measured 100 ms / 1,500 structural states /
40 constructions settings (p95 elapsed 105.2 ms, including atomic-operation overrun).
The session ceilings allocate 20 / 80 / 300 such work quanta: 2 / 8 / 30 CPU seconds,
30,000 / 120,000 / 450,000 states and 800 / 3,200 / 12,000 ordered verifications.
Duty limits are 50% / 65% / 75%, with an asynchronous cancellation-aware yield after
every slice. These are operational allocation choices, not a claim that any scope can
finish in those budgets. Phase K measurements and final tuning are recorded below.

Phase D initially capped retained payload estimates at 64 / 128 / 256 MiB.
Phase K raises the current defaults to 128 / 192 / 256 MiB, with byte-bounded LRU
reachability caches of 8 / 16 / 32 MiB inside those limits. Zero cache capacity disables
admission. A miss is recomputed, so eviction never creates a negative proof. The legacy
entry-count cache constructor preserves its original stop-admission behavior. Exact keys
include all 40 rows, piece, 180/recognition flags, kick variant, provider reference,
spawn constants and enumerator semantic identity. Unknown mutable custom kick providers
bypass the cache. Different boards never reuse a root-negative reachability answer.

Per-slice metrics include elapsed time, Windows per-thread CPU time, thread allocations,
structural states/results, ordered calls, new retained first moves, path discoveries,
best improvements and cache activity. Other platforms expose CPU as unavailable and use
active elapsed only for budget enforcement. Cumulative counters survive history trimming;
only the last 64 slice records are retained. Memory figures are conservative retained
payload estimates, **not** managed-heap measurements or process working set. Checking
occurs at atomic work boundaries, so one in-flight operation can exceed a quantum or
resident threshold; candidates remain provisional on a resource-limited stop.

Only changed visible routes/ranks, coverage or visited/completed depth states notify the
UI. Progress-only snapshots refresh internal telemetry without repainting it. Searching
snapshots may carry fully verified current-context recommendations; the Guide keeps those
candidates visible while work continues. Candidate counts never end discovery or imply
proof. NEXT cancellation, context checks before storage/notification and the UI's latest
context barrier remain in place. Authoritative lock reuse is added separately in Phase E.

Verification includes complete N1/N2 one-shot-versus-arbitrary-slice result, state-count
and ordered-call equality; continuation after five retained representatives; separate
slice/cumulative-state/memory stops; bounded metric history; publication coalescing;
unknown-flow and cancellation behavior; full-key isolation; LRU hit/touch/evict behavior,
oversized admission rejection and cancellation-safe admission. The Top-5 continuation
quota test seeds ranking fixtures; real-candidate legality is tested independently by
the unchanged exact movement/order/spin/after-board differential suites.

## Phase E — authoritative lock rerooting

Verified paths now populate a full-state prefix trie and transposition index. NEXT changes
still cancel publication immediately, while one bounded previous session may remain pending
for up to five seconds until an authoritative single-piece lock confirms the next root.
Matching requires the exact board, piece flow, hold knowledge, rule/scope key and visual
session/revision lineage. Hidden-cell uncertainty, clears, garbage, ambiguous flow or a
missing/stale boundary starts a fresh session instead. See [the reroot contract](TSPIN_SEARCH_REROOT.md).

Matched suffixes are rebound to the new ordered piece flow and reverified through SRS+,
spin, cleared rows, after-board and direct parity before entering the new candidate pool.
Their first move, depth and ranking are recalculated. Immutable full-key reachability
answers may be reused; root-relative structural frontiers and negative memo entries are
not transferred, and reused structural states are explicitly reported as zero.

Search, realtime and desktop Release suites pass. Tests compare rerooted and fresh
candidate keys/ranks/path counts, unfinished-session cancellation, rotation-alias
transpositions, queue extension/conflicts, TTL and lineage rejection, authoritative
boundary conversion, cache work reduction and stale-publication guards.

## Phase F — structural and catalog sharing

Discovery now solves each multiset/geometry once and independently verifies every
compatible NEXT/HOLD ordering. Corner alternatives share a live line-fill frontier.
Session-scoped full-key LRU catalogs provide covering/touching/piece/row/support
indexes; shared roof search uses exact mandatory-domain MRV. Cursor memo and dedup
keys use fixed-width placement-set values instead of repeated string joins.
See [structural sharing and solver selection](TSPIN_STRUCTURAL_SHARING_AND_MITM.md)
for the exactness argument, memory accounting, counters and differential evidence.
Search (157 checks), Realtime and Desktop Release suites pass.

## Phase G — exact MITM

The deep structural portfolio now includes resumable 2+2 / 2+3 / 3+3 half enumeration
and indexed joining. A shared-catalog estimator selects indexed DFS for forced domains
or half tables exceeding the frontier allowance, without changing the declared exact
scope. MITM joins retain the legacy line-fill witness and common relevance validation,
then use the same exact ordered verifier as DFS. Candidate provenance and per-generator
work counters report the backend actually used. See [the solver contract and evidence](TSPIN_STRUCTURAL_SHARING_AND_MITM.md).
Search (167 checks), Desktop and the final isolated Realtime run pass. Two earlier
physical NEXT samples exceeded the unchanged 100 ms bound; the linked contract records
the pass/fail measurements and the remaining intermittent physical-capture SLO risk.
Positive structural fixtures cover all setup counts three through six. Speedup is evaluated separately in
the final timed corpus, not inferred from algorithm choice.

## Phase H — bounded parking

Review profiles add exact one-parking lanes while live preview retains strict
scope. Reduced structural multisets share geometry; original NEXT/HOLD plans are
expanded through resumable all-lock parking cursors and the common exact ordered
verifier. Optional two-parking uses a deterministic first-move-diverse local beam
and cannot claim exhaustive coverage. Parking metadata is excluded from ranking
and physical path dedup, retained for suffix rerooting, and included in work/memory
metrics. Relevance is an effective option across structural and ordered removal
passes; core/connectivity/support safety conditions remain unchanged.
See [parking scope, verification and limitations](TSPIN_PARKING_AND_PATTERN_DB.md).

## Phase I — offline pattern database

A deterministic offline generator, bounded versioned binary codec, normalized
templates and exact-runtime adapter now supply an optional pattern lane. The
embedded test pack has 30 templates from four explicit seeds, including real SRS
TSD/TST and 24 one-setup constructions. Every runtime embedding is reverified on
the actual board and NEXT/HOLD flow; a pack's finite offline completion is never
a runtime certificate. Corrupt/absent/oversized packs fall back to exact search.
Search (197 checks), Desktop and Realtime Release suites pass. See
[the DB scope, ablation and evidence](TSPIN_PARKING_AND_PATTERN_DB.md) and
[generation commands/schema](../tools/TetrioParity.PatternDb.Generator/README.md).
The measured four-seed ablation does not establish a candidate-count improvement,
so the DB feature flag remains disabled by default. Phase K retains that decision
after the wider comparison; the small local gain is not a universal improvement.

## Phase J — deterministic restart portfolio

An optional stable-root-seeded generator diversifies actual plan/goal order using
bounded sampling windows and restart frontiers. It passes every candidate through
the common exact verifier and parity evaluator, merges gameplay duplicates without
reevaluation, and explicitly reports omitted/dropped heuristic work. A persistent
outer generator round robin prevents tiny slices from starving an enabled lane;
all auxiliary work shares session ceilings. Heuristic exhaustion does not finish
an incomplete exact search. Only independent exact exhaustion can justify a strict
scope certificate. Search (206 checks), Desktop and Realtime Release suites pass.
See [the portfolio algorithm, bounds and proof boundary](TSPIN_HEURISTIC_PORTFOLIO.md).

## Phase K — final UI, measured defaults and acceptance

The Guide presents current PARITY BEST, verified provisional recommendations,
search continuation and rerooted remaining depth. Main displays Top 5; the overlay
displays Top 3 with an additional-count marker. Detail includes real execution
options, cumulative/slice work, retained path/clear/quality/source counts, exact
cursor lifecycle, sharing, parking, DB, heuristic and reuse metrics. Null legacy
telemetry is explicitly unavailable, not replaced by invented counters.

Runtime controls resolve each profile's defaults and expose policy and optional
features. Final defaults are 128/192/256 MiB resident estimates and 8/16/32 MiB
per reachability/catalog cache, with MITM/DB/heuristic OFF. The measured memory
stops motivating the adjustment and the feature tradeoffs are in the
[final benchmark](TSPIN_ANYTIME_FINAL_BENCHMARKS.md).

All ten Release test projects pass, including 252 Search checks and the final
Desktop settings rerun. Real persistent N1/N2 searches match baseline on all 42
expanded-corpus conditions, with full gameplay/rank equality and no pool eviction.
A separate saved-candidate audit validates 581 distinct scenario/gameplay paths
and rejects all three negative controls, with zero invalid candidates.
The 21-case timed corpus covers all 100/500/1000/2000ms checkpoints, policy/profile
variants, actual reroot transitions and a positive exact MITM microbenchmark.
No result count, resource stop or heuristic output is mislabeled as a certificate.
The [final implementation report](TSPIN_ANYTIME_IMPLEMENTATION_REPORT.md) contains
the phase/commit map, architecture mapping, settings, complete test summary,
changed-file inventory and remaining limitations.
