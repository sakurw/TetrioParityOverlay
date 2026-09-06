# Architecture v5

## Design goals

The production path is organized around four invariants:

1. No fixed 100 ms wait is inserted. The newest available frame is processed.
2. Image observations are authoritative for the settled board; input is a low-latency prediction.
3. Axis, reference row, and parity are derived from each confirmed board; visual board lineage is tracked separately.
4. Search configuration exposes bounded `MaxTotalPieces=1..7`, execution profiles,
   construction policy and optional feature flags, alongside gameplay key bindings.
   T-Spin pivot/fill/roof regions remain automatic.

The real-time path is enabled only after acknowledging that it is for permitted
solo, replay, and development use. It must not be used during competitive or
multiplayer play.

## Projects and dependency direction

```text
TetrioParity.Desktop  (WPF composition root, settings, result UI, overlay)
  ├─ TetrioParity.Capture.Windows  (window discovery + GDI frame source)
  ├─ TetrioParity.Input.Windows    (foreground-scoped gameplay input)
  ├─ TetrioParity.Tetrio           (layout, NEXT, HOLD and board recognition)
  ├─ TetrioParity.Tracking         (SRS board prediction and resync)
  ├─ TetrioParity.Vision           (skin colour model and pixel classifier)
  ├─ TetrioParity.Engine           (ports, observations, reducer, real-time host)
  ├─ TetrioParity.Search           (goal-first T-Spin construction and ranking)
  └─ TetrioParity.Core             (board domain and parity analysis)

TetrioParity.Tetrio  ──> Core + Engine + Vision
TetrioParity.Tracking ─> Core + Engine
TetrioParity.Capture.Windows ─> Engine
TetrioParity.Input.Windows ───> Engine + Capture.Windows window identity
TetrioParity.Engine ──────────> Core + Search
TetrioParity.Search ──────────> Core
```

Native handles and GDI resources remain in the Windows adapters. Decoded BGRA
frames and OKLab/RGB555 details remain in Vision/Tetrio. Core has no WPF, Win32,
capture, or skin dependency.

| Project | Responsibility | Important boundary |
|---|---|---|
| `Core` | Immutable 10 x 40 board, axis/reference selection, and parity counting | `IAxisSelector`, `IReferenceRowSelector` |
| `Engine` | Timestamped observations, capture observer/recognizer ports, reduction, live-host lifecycle | `IFrameSource`, `IFrameCaptureObserver`, `IInputSource`, `IPieceClassifier`, `IHoldRecognizer`, `IBoardRecognizer` |
| `Capture.Windows` | Visible-window discovery, BGRA32 GDI capture, pre-drop observer delivery | `GdiWindowFrameSource` |
| `Vision` | Atlas-derived colour profiles, OKLab distance, rejection, RGB555 LUT | `ColorPieceClassifier` |
| `Tetrio` | Automatic screen layout, five-slot NEXT, HOLD content, temporal board recognition | Engine recognizer ports |
| `Input.Windows` | Exact-HWND foreground filter and ordered logical actions | `ForegroundWindowKeyboardInputSource` |
| `Tracking` | Active-piece/NEXT/HOLD flow, SRS movement, lock and line-clear prediction | `DeterministicBoardTracker`, `IRotationKickProvider` |
| `Search` | Piece-flow, automatic T goals/regions, structural exact search, ordering, reachability, post-spin ranking | `GoalDirectedTSpinSearch`, `IGoalDirectedTSpinSearch` |
| `Desktop` | Composition, rules confirmation, key configuration, mock and overlay | No recognition logic should be added here |

## Existing large-file exceptions

New production components in this work are kept below 700 lines. The following
pre-existing files are explicit exceptions; counts include blank lines at the
Phase 12 review checkpoint, not a claim that every existing file was made small.

| Existing file | Reviewed lines | Reason retained in this change |
|---|---:|---|
| [MainWindow.xaml.cs](../src/TetrioParity.Desktop/MainWindow.xaml.cs) | 1,137 | Remaining WPF view, drawing, calibration/overlay, settings and composition. A complete UI reorganization is outside this change. Observation reduction, HOLD/epoch rules, search requests and live resource ownership have moved to independent application types. |
| [OrderedConstructionVerifier.cs](../src/TetrioParity.Search/Ordering/OrderedConstructionVerifier.cs) | 1,043 (baseline 1,019) | Existing exact ordered-proof boundary couples early T terminals, parking/removal, reachability, spin and clear evidence. This change preserves that verified contract while adding the shared flow/terminal prerequisites; redesigning its complete proof pipeline is a separate task. |

The MainWindow checkpoint contains no `DisposeAsync`, `FinishSession`,
`new DecisionAnalysisRequest`, `ObserveHold` or `BeginEpoch` implementation.
Partial startup ownership is in `LiveSessionStartup` (161 lines), application
coordination in `LiveAnalysisController` (126), and run/join/disposal in
`LiveSessionLifecycle` (81), with shared cancellation ownership in
`LiveSessionCancellation` (42). These exceptions do not relax the size rule for new
components or introduce a second verifier, flow authority or lifecycle owner.

## Runtime data flow

The live application boundary lives under `Desktop/Live`.
`LiveAnalysisController` composes observation transport, state reduction and lifecycle;
`LiveObservationCoordinator` owns pre/post-dispatch identity guards and recognition-thread
NEXT invalidation; `LiveSessionLifecycle` joins both consumers before resource disposal.
`LiveBoardObservationCoordinator` owns board/input/NEXT ordering and the commit gate;
`LiveRecoveryCoordinator` owns reset, calibration and history-recovery transitions.
`LiveDecisionSearchBridge` constructs requests and exact authoritative lock evidence.
`LiveAnalysisRuntime` is the application-owned mutable state; `LiveViewState` is its
immutable presentation projection. These services never reference WPF controls.
MainWindow reads configuration and renders controller notifications.

`LiveSessionStartup` owns partial acquisition of capture, input and the decision
coordinator through factories. A failure or cancellation before handoff unwinds
successfully acquired resources in reverse order, attempts every cleanup and
preserves the original failure alongside cleanup failures. Once the run task is
handed to `LiveSessionLifecycle`, that lifecycle alone joins and disposes live
resources; startup clears the application state afterward. Starting/stopping
guards and application-state dispatch are owned by the controller/startup pair,
not duplicated as resource-lifetime policy in the view.

`LiveSessionCancellation` serializes concurrent stop/finally cancellation and
retains cancellation-callback failures without interrupting cleanup. Startup
rollback includes those failures alongside acquisition and disposal errors.
The running lifecycle still joins both consumers and attempts every resource
disposal if cancellation callbacks, stopping notifications or pre-disposal
callbacks throw. Each stopping/final notification subscriber is attempted;
notification failures, including final notifications, are retained in the
returned `LiveSessionCompletion.Failure`.

`PieceFlowDiagnosticsPresentation` projects immutable canonical history into text.
Unresolved and recently closed HOLD transactions are merged by intent ID, with
unresolved entries first and at most eight transactions shown; omitted counts are
explicit. Epoch/turn, evidence times, before/expected transitions and reconciler
counters remain diagnostics, not a second HOLD state machine. Unknown content or
availability stays unknown. `SearchDiagnosticsPresentation` likewise formats
exact lanes, all current queue views, auxiliary generators and both DAG stores
without changing rank, pruning or completeness.

`CausalPieceFlowHistory` is a compatibility facade over one `PieceFlowReconciler`.
Its bounded event buffer, hypothesis reducer and unanimous-fact projector are the
only public CURRENT/HOLD/NEXT authority. UI and search never fall back to predicted
tracker flow. `DeterministicBoardTracker` consumes confirmed flow and retains only
disposable movement/lock predictions; an unknown canonical CURRENT clears stale
pose evidence rather than inventing a spawn pose. Temporal board evidence is
independently reconciled by the board-history components.
HOLD and Hard Drop keys are intents, not accepted game transitions. Dedicated
input/HOLD/NEXT/lock reducers reconcile them in capture-time order. Explicit game
epochs discard old pending transactions on connection, scene/retry, layout/player
and recovery boundaries. The exact contracts are documented in
[HOLD vision and piece flow](HOLD_VISION_AND_PIECE_FLOW.md).
The staged migration and validation receipts are in [HOLD7 implementation log](HOLD7_IMPLEMENTATION_LOG.md).

```text
visible, restored TETR.IO client
           │
           ▼
GDI BitBlt BGRA32 producer @ target 60 Hz
           │
           ├─► synchronous 10 x 20 capture observer
           │          │
           │          └─► 360-entry compact board-evidence ring
           │                         │
           │                         └─► temporal settled-board history
           │
           └─► capacity 1 Channel<CapturedFrame>, DropOldest
                              │
                              └─► full-width layout search
                                      │
                                      └─► leftmost valid board + optional latest NEXT
                                      │
configured input ─► exact foreground HWND ─► SRS prediction
                                      │
                                      ▼
                     image-authoritative board resynchronisation
                                      │
                         confirmed settled-board snapshot
                                      │
                    NEXT / HOLD / Hard Drop CURRENT lineage
                                      │
                                      ▼
          axis + downward-TSD d+2 reference + parity recount
                                      │
                                      ▼
                 LEFT / RIGHT / axis column / reference-row UI
```

The capture producer and analysis consumer are independent. Before a full frame can
enter the capacity-one `DropOldest` channel, `IFrameCaptureObserver` borrows it
synchronously and, once layout is known, copies only the classified 10 x 20 cells,
confidence, sequence and capture timestamps into a 360-entry ring.
The observer never retains the borrowed
BGRA memory. If recognition is slower than capture, the discard callback releases the
pooled full-frame buffer; stale full images are not replayed. The compact board evidence
is drained in causal order so an intermediate lock is still available to reconciliation.

The target cadence is 60 frames per second, so a new capture opportunity normally
occurs about every 16.7 ms. This is not a fixed sleep added to recognition and is
not an end-to-end latency guarantee. A high-confidence NEXT shift may be emitted
from its first frame. Ambiguous evidence uses the following captured frame,
rather than a 100 ms timer.

There is no replay-file parser or replay-control subsystem. Replay analysis uses the
same capture path against the board and any NEXT currently rendered by the TETR.IO client.

## Latest-only publication and persistent anytime decision analysis

Decision search is downstream of an image-authoritative settled board. It never advances
or replaces tracker state.

```text
confirmed BoardSnapshot + tracked CURRENT/NEXT/HOLD + MaxTotalPieces
                       │
                       ▼
              DecisionAnalysisRequest
                       │
                       ▼
 LatestDecisionAnalysisCoordinator (capacity 1, DropOldest)
                       │
                       ├─ invalidate older publication / PendingReroot
                       └─ worker Task, not capture/vision/UI thread
                                      │
                                      ▼
 PersistentTSpinSearchSession (same context -> repeated budgeted slices)
   -> weighted depth / clear / generator scheduler
   -> shared multiset geometry -> resumable line-fill/MRV + scaffold/roof / MITM
   -> optional parking / pattern DB / deterministic heuristic candidates
   -> ordered NEXT/HOLD + SRS reachability + spin rule
   -> UnifiedTerrainTransitionEngine -> after-board direct recount
    -> verified state DAG + bounded positive frontiers / candidate pool
    -> Top 5 + separate coverage
                                      │
                                      ▼
              ContextId recheck before publication
                                      │
                                      ▼
                 CurrentDecisionAnalysis
```

The coordinator's work channel has capacity one and `DropOldest`. Submitting a different
decision fingerprint increments `ContextId`, cancels the active search, and queues only
the newest request. Re-submitting the same board/piece-flow/search fingerprint refreshes
observation metadata without restarting completed or active work. A result is published
only when it is not cancelled and its `ContextId` is still latest; the Desktop dispatcher
checks the same identity again.

Recognized NEXT changes also call `ObserveNext` on the recognition thread, before
WPF dispatch and board-history reconstruction. A fresh, confident changed queue
advances the context and cancels active work immediately. Duplicate refreshes,
old timestamps, uncertain observations, and foreign host/session callbacks do not.
Each live request carries the timestamp of the NEXT actually applied by the UI;
a newer input/board timestamp cannot disguise a stale queue submission. Such
submissions are rejected without cancelling newer valid work. Desktop publication
checks the coordinator's current identity as well as its displayed snapshot.

Latest-only publication is not a cost bound. `PersistentSearchOptions` resolves the
LivePreview/ReviewBalanced/ReviewDeep slice, cumulative CPU/state/ordered, resident
memory, cache and duty limits independently. The execution options are part of the
decision fingerprint and are shown from actual telemetry, not duplicated UI constants.
The initial 100 ms / 1,500-state / 40-result quantum is a slice, not a session lifetime.
Unfinished structural stacks, pending exact checks, the candidate pool and exact-key
caches survive it. A cancellation-aware asynchronous yield enforces the duty setting.
The measured default choices and optional generator flags are recorded in
[the final anytime benchmark](TSPIN_ANYTIME_FINAL_BENCHMARKS.md).

The slice time is a computation budget, not a debounce, capture delay, or
presentation delay. The finite immediate-T movement query completes first and seeds the
ranked candidates without structural node/memo limits; NEXT/caller cancellation applies to it.
Its elapsed time is charged to that slice and to the cumulative session allowance.
The immediate query covers CURRENT T, a known held T, and the first NEXT T through
an available empty HOLD. Logical sources share the physical BFS but retain distinct
HOLD first moves. Per-source and per-clear funnels expose reachable/rotation-ended
locks, spin, clear, parity, retained and displayed counts in detail and publication logs.
`TwoPieceExactLayer` then enumerates every legal setup lock followed by every terminal
T lock, rejecting intermediate clears. It is independent of structural goal sampling,
relevance and beam policy. Its cursor shares reachability caches and alternates with
N3..7 structural work; one finite Core BFS is the atomic, cancellable work unit.
Known-plan exhaustion is separate from unknown CURRENT/HOLD/NEXT scope. A missing
alternative empty-HOLD draw prevents completeness even when a known T can already fire.
An explicit `PieceFlowPlan.TerminalPrerequisite` also permits the terminal-only
`UnknownFreshSpawnThenKnownHeldT` case: the final known setup exhausts the exact
known NEXT prefix and leaves a known T in HOLD. The lock re-enables HOLD, but no
unknown CURRENT state or additional unknown setup is fabricated. On the actual
before-terminal board, every I/J/L/O/S/T/Z Core spawn must be in bounds and empty
before the ordinary held-T reachability/spin proof can run. Checking only the
root board or T's spawn is insufficient. This can use CURRENT plus NEXT5 and held
T for seven locks while analysis remains `Incomplete / UnknownQueueSuffix`.
Newly observed NEXT rebinds the trace to an ordinary analyzer plan when possible;
the public piece-flow authority and the initial known-CURRENT gate are unchanged.
See [seven-piece lanes and scope](SEVEN_PIECE_TSPIN_SEARCH.md).
Terminal goals also retain a complete finite set of potential final rotation entrances,
reusing Core kick evidence and the existing pattern witness. Structural DFS/MITM prune
only monotone empty conflicts, not presently missing support or earlier-kick blockers
that future setup/parking may supply. Row-signature caching, relaxed cell-capacity flow,
and support/piece-flow subset DPs are necessary-condition filters before the same exact
ordered verifier. Incomplete budgets fail open; setup-T early terminals are not pruned
using impossibility of the later full plan. See [pruning proofs](TSPIN_SEARCH_PRUNING_PROOFS.md).
The [production pattern compiler](PRODUCTION_PATTERN_DB.md) uses the same template,
normalizer and codec, validating explicit input orders and final spins with Core.
Its finite 5,040-input grammar produces 1,413 strict/one-parking TSD/TST templates;
the default catalog retains the former 113 references as well. The separate 1,291
two-parking templates are provisional and never silently enter the default catalog.
Neither component completeness nor catalog exhaustion proves runtime completeness.
Pattern embeddings rotate across depth/clear buckets and always undergo runtime
piece-flow and ordered verification before presentation.
`OrderedPrefixKernelSearch` independently joins actual two/three-lock Core prefixes
with a remaining template kernel. Prefix cells can supply support missing at the
original root. Canonical board/flow nodes retain distinct ordered geometry/HOLD
witnesses. Actual support/flow DPs and surviving rotations guard the join, followed
by full-root ordered verification and parity evaluation; stored edges or witnesses
grant no authority. Depth/clear/prefix buckets and the session's fifth generator
slot retain cancellable frontiers across slices. Operational limits and finite
auxiliary exhaustion are always provisional evidence, never an exact certificate.
`GoalWorkScheduler` uses nine independent queue views over the same exact buckets.
The initial all-depth pass, clear-class 5:3:1 weighting and at least half anchor
service per clear class preserve progress independently of hole/parity/novelty hints.
Pattern hints consume the existing shared index; absent information remains unknown.
The heuristic portfolio has separate bounded reservoirs and makes no anchor proof.
Reserved quantum remainders and pending-proof origin queues survive slice boundaries;
`GoalQueues` and `PortfolioQueues` report separate cumulative execution counters.
`BeamStackCandidateWork` adds a sixth independent generator for total depth 4..7.
Its Core-ordered cursor partitions by depth, clear, actual first move, terminal
orientation and pivot band. Every layer retains sorted width-dropped ranges;
exhausted child layers pop and advance their parent's next beam boundary.
Only the finite strict goal envelope is searched, and each offered full construction
passes the existing root ordered proof and post-clear parity evaluation.
Beam width changes order, not permanent admission; operational limits still leave
provisional work. Both beam-stack and prefix/kernel remain default OFF; measured
limits and the accepted configuration are recorded in the
[HOLD7 final acceptance report](HOLD7_FINAL_ACCEPTANCE.md).
Cancellation is cooperative, so total search time is not guaranteed to be at most 100 ms.
The historical 60/100 ms one-shot comparison is recorded in
[event quality and NEXT search guard](EVENT_QUALITY_AND_NEXT_SEARCH_GUARD.md).
In the historical Phase 9 comparison, the former 60 ms
profile observed P95/P99/max search times of 69.228/74.264/74.891 ms over 210 calls.
This is search-call timing on one machine and corpus, not capture-to-display latency or a
cross-machine guarantee. Board publication and the latest-only search worker are asynchronous,
so maxima from separate microbenchmarks are not added and presented as an end-to-end result.

Resource stops (`NodeLimitReached`, `MemoryLimitReached`, and `TimeLimitReached`)
are provisional: every returned candidate is exactly verified, including candidates
found in an unfinished layer, but the unexplored scope is not certified absent.
Capacity-one/latest-only coordination prevents stale publication and queue growth;
the explicit cumulative profile bounds stable-context work independently.

Goal production is a deterministic lazy enumeration, so cancellation or an earlier
certificate does not materialize later unused goals. Fixed-lower-band validation is
cached per fill-bottom row, and line-fill/scaffold stages share one canonical placement
catalog and a goal-fixed dependency anchor per structural solve. Successful terminal
leaves are bounded separately from transposition memo state, and impossible final-piece
branches are rejected before leaf construction. These changes reduce temporary work;
they do not guarantee that every three-piece position completes under the live profile.
A complex three-piece regression still returns its immediate ranked candidate with
`NodeLimitReached`, which remains provisional.

`DecisionAnalysisRequest` copies the authoritative board and known piece-flow prefix.
Unknown CURRENT/HOLD/NEXT values remain unknown. The request carries the movement/spin
profile, an independently known event axis when available, and total-piece limit 1..7.
The terminal T counts toward this limit. Manual pivot, fill, margin, or roof settings are
not part of the request.

Candidate discovery schedules all reachable depths fairly and stops at the first line-clear T-Spin on each
physical path. Setup line clears are outside this model. N1/N2 use the full finite
movement scope without a fixed-well prerequisite. N3..7 structural goals require the fixed-well
lower band and use an automatically derived full-width construction envelope. Structural
geometry is verified again in exact CURRENT/NEXT/HOLD order and through shared SRS/spin
rules. Every accepted terminal passes through `UnifiedTerrainTransitionEngine`; ranking
quality is authoritative only from a separate recount of `Simulation.AfterBoard`.

Normally this recount uses the independently resolved next-TSD frame. If that
future frame is absent but the engine has already proven an `ExactAffine` event
frame and canonical post parity, the same recount/classifier can use that event
frame (`ResolvedEventFrame`). No future axis or row is invented, Invalid evidence
still fails closed, and existing resolved next-frame results are unchanged.

Results are grouped by distinct `FirstMoveKey`. Semantic rank is quality certainty,
fewer SFinder post-spin holes, `Balanced > OneSideDisturbed > BothSidesDisturbed`,
more cleared lines, Full over Mini for equal clears, then fewer total pieces.
The hole count uses the entire collapsed `Simulation.AfterBoard`: an empty cell
counts if its immediate upper neighbour is occupied. It is not buried cavity volume.
Optimistic frontier ranks require zero holes, and hole-bearing candidates cannot
establish the maximum-quality early-stop certificate. See
[hole ranking and calibration](HOLE_RANKING_AND_BOARD_CALIBRATION.md).
Orientation (down, sides, up), HOLD count, optional input cost, and coordinates are
presentation-only tie-breaks. Completeness keeps
`CompleteAutoScope`, certified best-only and certified Top 5 conditions, unknown input,
and resource/cancellation stops distinct. `CertifiedBest` proves only the first semantic
rank and does not imply that the remaining Top 5 or its tie set was enumerated.

The current decision boundary has primary-display priority:

1. A current recommendation renders `PARITY BEST`, terminal TSM/TSS/TSD/TST, holes, total pieces,
   post-spin quality, completeness, and `OBS/SAME/FIRST/PATH/GOAL`.
2. Searching, unavailable, failed, or completed-without-candidate states retain the
   current-board parity when available and add current search status.
3. The latest committed T boundary has a separate compact `検知` line in the application
   and OBS window. It remains readable across Searching/Completed decision states and
   following non-T locks, then clears at the next T boundary or explicit reset. This latch
   never replaces current parity or `PARITY BEST` and is not a separate previous-result panel.
4. The main application keeps the ranked Top 5 in an always-visible panel outside
   `ParityDetail`; the expander includes raw parity, coverage, provenance, actual profile,
   retained clear classes, per-depth/generator work, cursor/cache/reroot reuse and resource diagnostics.
   The 960 x 430 default OBS overlay adds search state, max-piece bound, board revision,
   elapsed time, effective budget, and the first three ranked moves plus the remaining-count
   indicator. Guide text distinguishes continuing unproved results and rerooted remaining depth.

Search details retain separate goal/portfolio queue counters, pruning funnels,
prefix/kernel joins, Beam-Stack/deferred work, verified/positive DAG storage and
new-root re-verification counters. Large beam partitions are bounded to twelve
entries with an explicit omitted count. A conditional terminal is labelled as
an all-seven-kind fresh-spawn check followed by known held T; an earlier terminal
does not inherit the unused full plan's prerequisite. The view always separates
an exactly verified candidate from provisional or incomplete search coverage.

Verified paths and search coverage are separate. `CandidateDiscovery` never stops because
one best candidate or five representatives exist. Its pool retains at most 64 paths and
protects the best five distinct current moves before applying diversity reserves; neither
discovery order nor source changes semantic rank. Auxiliary heuristic exhaustion cannot
certify coverage. Exact one-shot proof objectives remain explicitly available; independent
exhaustion of the declared exact scope may certify it even when a supplementary generator
was only heuristic.

NEXT invalidation retains the old session only for a later authoritative single-lock
boundary. `ExactLockBoundaryMatcher` is shared by verified suffixes and unfinished
positive prefixes. It requires an authoritative single tetromino lock, known hidden
cells, no clear or garbage, the exact before/after boards and placement geometry,
known CURRENT/HOLD and uniquely established HOLD action, and unchanged scope,
policy, objective and complete rule key. Confidence is absent or finite in 0.70..1.
The next flow must preserve the complete unconsumed old NEXT prefix; only a newly
observed suffix may be appended. Session/revision/source-time lineage is checked
by the coordinator. Unknown or ambiguous evidence rejects reuse and starts fresh.

`VerifiedPlanTrie` retains its API name but shares exact state nodes as a DAG.
Keys contain all 10 x 40 board cells, immutable original queue and consumed index,
CURRENT, HOLD content/knowledge/availability, locked-piece count, scope, rules,
objective and construction policy. Equality is not a hash-only test. Different
tilings, orders, first moves and HOLD histories retain separate ordered witnesses
and terminal suffix references even when their endpoint nodes are shared. The
`VerifiedDag` snapshot separates shared labeled edges, new-edge transpositions
and duplicate complete paths. This store is independent of the 64-path display
candidate pool and is included in the session resident estimate.

`PositiveFrontierDag` separately stores receipts for at least two no-clear setup
locks proved by the Beam cursor's shared Core BFS. A receipt proves its prefix,
not that a terminal exists. Canonical keys include full endpoint board/flow,
remaining depth and turns, goal masks/envelope/terminal prerequisite, rotation
alternatives and surviving bits; the original queue/rules/scope remain fixed for
the index lifetime. Different consumed orders and HOLD actions remain separate
witnesses, not restrictions on sharing identical future states. The default
`PositiveFrontierCapacity` is 256 witnesses, 0 disables storage, and the allowed
maximum is 65,536. FIFO eviction only forgets positive work and permits recomputation.

After the same exact first-lock match, remaining placement IDs, turns and flow
are rebased into a new-root seed. The successor rechecks every remaining step,
SRS, spin, relevance/removal, parking, actual clear and post-clear parity before
publication. Verified suffix reuse additionally requires identical before-terminal
and after-clear boards and actual cleared rows. A missing fixed-well lower-band
discovery witness alone does not discard an already proved suffix: the axis stays
null unless independently valid, while scope/policy and physical proofs remain
mandatory. Event-axis changes also require new-root parity evaluation, not a
fabricated axis or reuse of the old rank.

The unknown-CURRENT endpoint of a terminal prerequisite is never admitted to either
DAG; earlier fully known prefixes can still be retained. Root-negative memos,
structural stacks, exhausted branches and old beam/deferred exclusions never cross
boards. Immutable catalog/reachability entries only hit on their full keys.
`PositiveDag` storage and `ReusedPositiveFrontiers` / `ReusedPrefixLocks` / later
frontier ordered-verification results have separate metrics; the older
`ReusedStructuralStates` remains zero. Neither a DAG hit nor auxiliary exhaustion
certifies coverage. The Phase 11 checkpoint passed all ten regression runners
(Search 435) with zero Release warnings/errors; these are historical checkpoint
counts, not the final Phase 12 acceptance totals. The
[HOLD7 final acceptance report](HOLD7_FINAL_ACCEPTANCE.md) and
[benchmark record](TSPIN_SEARCH_BENCHMARKS.md) own final runtime comparisons,
accepted defaults, validation totals and remaining limits.
See [Phase 11 contracts](SEVEN_PIECE_TSPIN_SEARCH.md),
[earlier reroot contracts](TSPIN_SEARCH_REROOT.md),
[structural sharing/MITM](TSPIN_STRUCTURAL_SHARING_AND_MITM.md),
[parking and patterns](TSPIN_PARKING_AND_PATTERN_DB.md), and
[deterministic heuristic discovery](TSPIN_HEURISTIC_PORTFOLIO.md).

Detailed algorithms and measured limits are documented in
[TSPIN_GOAL_DIRECTED_SEARCH.md](TSPIN_GOAL_DIRECTED_SEARCH.md),
[TSPIN_AUTO_SEARCH_REGION.md](TSPIN_AUTO_SEARCH_REGION.md), and
[TSPIN_SEARCH_BENCHMARKS.md](TSPIN_SEARCH_BENCHMARKS.md). Candidate-specific spin
recognition, evidence freshness, and structured diagnostics are documented in
[TSPIN_RECOGNITION_PIPELINE.md](TSPIN_RECOGNITION_PIPELINE.md).

## Observation authority and reconciliation

| Observation | Role | Commit policy |
|---|---|---|
| Settled-board image | Authoritative state and drift recovery | Seeds/resynchronizes the visible locked field into the 10 x 40 domain |
| Rendered active + ghost | Settled-board contamination mask only | Enumerate bounded structural hypotheses; never publish its kind as CURRENT |
| NEXT image | Piece identity and spawn/lock transition | Accept high confidence immediately; validate ambiguous or unexpected shifts |
| Configured key action | Placement hypothesis and lock boundary | Never publish its predicted board or parity before visual commit |

`TetrioNextQueueRecognizer` identifies five NEXT pieces by colour and validates
queue shifts. `TetrioBoardRecognizer` and its temporal tracker compare successive
frames, queue transitions, and valid tetromino placements so a moving/ghost
piece is not accepted as settled merely because it appears in one image.

`DeterministicBoardTracker` consumes serialized NEXT and logical input events for disposable prediction. It models
spawn, movement, soft/hard drop, HOLD, lock, clear, Retry, and 90° SRS kicks. The first
NEXT snapshot by itself does not reveal CURRENT. Within that prediction only, a Hard Drop promotes the previous
`NEXT[0]`, a known-empty HOLD consumes that same queue head, a known occupied HOLD swaps
the held kind, and a strict one-entry NEXT shift can support a promotion. Public CURRENT/HOLD/NEXT
are always replaced with the reconciler's unanimous evidence-backed snapshot;
an input-only promotion or swap is never copied back into the authority.

The temporal tracker still retains bounded raw and active/ghost-normalized locked-field
hypotheses during initial/reseed recovery. This prevents moving and ghost pixels from
entering committed terrain, but its inferred rendered kind is not transported to
CURRENT. When board history is lost, the pose is suspended while independently proven
NEXT/HOLD CURRENT lineage can continue through confirmed NEXT/lock evidence. Missing or
contradictory queue evidence remains unknown.

Physical Down/Up events cannot uniquely reconstruct TETR.IO's internal DAS, ARR,
SDF, gravity, natural lock delay, or every room-specific behavior. Prediction is
therefore a hypothesis only and is never sent to parity or displayed as settled.

The fusion path separates Hard Drop intent generation, NEXT `QueueEpoch`, and legal
locked-board `BoardRevision`, while every accepted input also keeps a session-scoped
monotonic `BoundaryId` and source timestamp. `CapturedFrame.TimestampTicks` is sampled
immediately before `BitBlt`; a frame consumes only boundaries whose input time is not
later than that conservative capture-start time. Queue-first provisional boundaries are
kept as tombstones, so a delayed Hard Drop/HOLD merges into the same physical edge
instead of appending another one. Repeated-NEXT overlap is represented as a cumulative
set of placement-count/piece-prefix hypotheses rather than one guessed shift. New queue
revisions compose with that set; acknowledged Hard Drops, known-empty HOLD consumption,
and existing pending locks are accounted for before pixels select a lineage. Each
hypothesis element retains its queue-revision timestamp and explicit-input status, so a
late callback is applied to the correct revision segment. Partial commits consume only
the proven prefix and preserve the remaining hypothesis suffix.

The deterministic tracker does not compare NEXT against the timestamp of unrelated
inputs. It keeps a source-specific last-accepted time plus a causal not-before boundary:
Move/Rotate do not advance it, while Hard Drop, HOLD, Force Lock, Retry, and explicit
queue generations do. This prevents a valid delayed NEXT frame from being rejected once
and then permanently hidden by recognizer deduplication. If active kind is unknown, a
HOLD may account for a queue shift only when the hold slot is proven known-empty and
available; every other shift is unattributed and invalidates board authority.

`TemporalBoardTracker` retains at most 360 chronological raw board samples, including
capture-side evidence from full frames discarded by the latest-only channel. Each
reconciliation pass replays that history first, one legal edge at a time. If no
intermediate image proves the edge, it searches the current/stable image to depth 3
under a global 8,192-candidate budget. History replay and legal search share a 35 ms
wall-clock deadline per pass. Reaching either limit fails closed without pruning
competitors and claiming false uniqueness. Exact shallow matches also fail closed when
an unsearched depth differing by a multiple of five could have the same occupied-cell
count after the corresponding line clears.

### Garbage-rise reconciliation

The board recognizer classifies low-chroma grey cells on the visible 10 x 20 field as
`CellKind.Garbage`; sparse grey detections are rejected before temporal matching. A
structural TETR.IO garbage row is proven by exactly nine `Garbage` cells and one hole.
Only consecutive structural rows beginning at the observed bottom edge can represent a
rise.

For every one-lock candidate, `TemporalBoardTracker` first performs the legal placement
and line collapse. It then evaluates `n = 0..k`, where `k` is the number of consecutive
observed structural bottom rows: shift the post-clear candidate up by `n`, insert the
observed garbage rows at the bottom, and score the whole visible result against the same
raw image. Hole columns are therefore read from pixels rather than predicted, and may
differ between rows. A coloured active/ghost pixel may temporarily occupy the hole; the
nine grey cells remain the structural proof. Normal and risen outcomes compete in one
candidate set, and only a unique match passes.

A rise is not another placement. When it is present in the first complete post-lock
frame, it shares that placement's visual transition. If one or more rise batches render
later, each uniquely proven `accepted -> shift(n) + observed rows` update advances
`BoardRevision` once with `PlacementCount = 0` and does not consume a pending lock.
This preserves immediate lock publication while supporting split rendering. The result
reports the observed count as `GarbageRowsAdded`. Chronological raw history applies the
combined operation one legal edge at a time when several locks are pending.

The temporal recognizer currently observes only the visible 20 rows. If a unique shift
would move any previously confirmed occupied cell above that window, it emits
`history-lost-hidden-rows` once and latches recovery until Retry/reset; it never
re-seeds the cropped visible rows. Non-standard grey rows, non-bottom insertion, and
ambiguous rise counts likewise fail closed.

Fail-closed does not mean waiting forever. With at most three pending placements,
rebootstrap requires eight processed failure frames and at least 50 ms for new causal
evidence. If more than the three-placement search depth is pending, the frame
requirement drops to two, while the 50 ms minimum remains. The tracker then emits
`HistoryLost` and resets visual lineage. Each recovery frame enumerates the exact
same-kind/same-orientation/same-X active/ghost normalization plus the bounded collapsed
four-cell locked-board hypotheses described above. A new `StableConsensus` seed requires
one hypothesis to remain consistent across three chronological frames; different
candidates are never combined, and a collapsed CURRENT additionally needs motion proof.
A queue/input causal change restarts the consensus. Desktop clears the commit gate, so
no axis, reference row, or parity is published while the settled board is unresolved.
Once the recovered board is authoritative, axis and reference are derived immediately.
Parity resumes when the axis is interior and its two adjacent columns have an occupied
cell on the same row.

For placement evidence, the commit gate validates
`BoardRevision - ParentBoardRevision == PlacementCount` and consumes the same number
of pending lock intents. A structural garbage-only transition instead requires
`PlacementCount == 0` and a visual revision span of exactly one; it never consumes a
lock intent. Connected revisions are drained in order. A clear-bearing multi-placement
span is accepted only when chronological raw history proves and commits each edge; the
fallback sequence search fails closed instead of publishing a board whose visual
lineage is not proven. A legal visual successor can commit without a Hard Drop callback,
while a later source-timestamped callback is paired as metadata. Board and clear
lineage therefore advance atomically. Parity is then derived from the resulting
confirmed board; there is no debounce timer or `pending.Count > 1` stop.

A missing parent revision is also bounded. The gate buffers legal gap observations to
allow ordinary reversed delivery, but the fourth observation that still cannot connect
emits and latches `HistoryLost`. Pending generations, buffered observations, and
unmatched visual locks are cleared. Desktop resets the gate, uses the latest legal board
as a fresh `InitialSeed`, and discards its clear metadata because the missing lineage
cannot prove it. Its visual revision becomes the new parent for subsequent observations.
The new seed's axis and downward-TSD `d + 2` reference are recalculated immediately;
parity is available when that reference resolves.

An ordinary visual-history-loss observation deliberately carries the previous accepted
board while the raw recovery candidate is unproven. Desktop never treats equality with
that old board as continuity evidence. An explicit recovery epoch can preserve
independently confirmed canonical CURRENT/HOLD/NEXT for a same-session/layout
board-only gap with matching NEXT; pending transactions and turn/availability lineage
are always discarded. Hidden-row loss, layout/player identity changes and Retry reset
piece flow. Disposable tracker predictions are never sufficient preservation evidence.

Retry is a hard barrier rather than an ordinary timestamped input. It increments the
vision `SessionId` on the input-consumer thread, clears queue/input/visual lineage, and
forces the deterministic tracker to reset even if a newer frame callback ran first.
Desktop and the temporal tracker immediately share a known-empty V1 board.
That input-created board seed does not prove an empty HOLD or initial visual state.
Canonical HOLD/CURRENT remain unknown until new-session evidence arrives.

The input-readiness barrier then requires two consecutive qualifying board frames with
strictly increasing capture-start timestamps and colour confidence `>= 0.70`; replaying
the same timestamp never increments the counter. A candidate is either truly empty, a
legal active tetromino touching the spawn band, or a disjoint active/ghost pair of the
same kind, orientation, and X origin. A non-empty candidate equal to the last available
pre-Retry 10 x 20 fingerprint is rejected as stale.

A Hard Drop/HOLD callback received before readiness is recorded only as tentative
quarantine metadata, not as a normal lock boundary. Fresh post-input first-placement pixels can
promote the causally eligible tentative batch, after which the temporal tracker must
prove a legal successor from empty V1; the callback alone cannot advance the board.
If neither readiness nor legal first-placement evidence is available, fresh
non-pre-Retry evidence triggers explicit `HistoryLost` recovery. The old fingerprint
is never adopted as a new board. Captures whose start predates Retry and all old-session
callbacks/evidence are rejected; queue epochs restart at one and never serve as visual
IDs. The exact Retry gate and finite fallback criteria are documented in
[REALTIME_VISION.md](REALTIME_VISION.md).

For a real NEXT transition, the old NEXT head is the newly promoted active piece,
not the piece that just locked. The temporal recognizer tracks active identity
separately. When the previous active is unknown or HOLD changed it, all seven piece
kinds and legal placements are scored against the image; only a unique match is
accepted. 180° kick tables remain replaceable through `IRotationKickProvider`.

## Capture boundary

`GdiWindowFrameSource` captures the selected window's client rectangle with
`BitBlt` into a top-down BGRA32 DIB. Its causal `TimestampTicks` is sampled immediately
before `BitBlt`. An input that arrives while pixels are copied cannot be proven visible
and is deferred to the next capture. `CaptureCompletedAtTicks` is sampled immediately
after `BitBlt` for diagnostics; the slower managed copy follows. The capture observer
runs synchronously after that copy but before the frame enters the latest-only channel,
so it can retain compact board evidence even if the full frame is dropped. The source
checks that the exact window still exists and is not minimized. Capture buffers come
from `ArrayPool<byte>` and are always returned.

This implementation observes pixels currently visible on the desktop. The target
must remain restored, and its board/NEXT area must not be covered. This is an
adapter constraint, not a recognizer requirement: a future Windows Graphics
Capture implementation can replace `IFrameSource` without changing tracking or
parity.

On live connection the main window minimizes and the non-activating HUD is placed so
its native rectangle does not intersect the target client. Placement tries free space
on the target monitor, then another monitor, and finally outside the virtual desktop;
an already-visible HUD is repositioned as well. `GetWindowRect` and `SetWindowPos` keep
this calculation in physical pixels, and placement is rechecked after a move because
WPF can resize the 960 x 430 DIP window across mixed-DPI monitors. The HUD explicitly
applies `WDA_NONE`, uses the stable title `TETR.IO Parity Overlay`, and is an opaque
application window rather than a hidden tool window. It is therefore visible to Display
Capture and can be selected independently as an OBS Window Capture source. A real GDI
regression confirms that HUD pixels remain present in display-style capture. The current
target capture sees occluding desktop pixels too, so a manually moved HUD must remain
outside the target client.

## Vision boundary

The known skin atlas is decoded before capture starts. `MinoSkinProfileBuilder`
derives three robust prototypes per tetromino (dark, base, highlight). Classification
uses perceptual OKLab distance, requires both an absolute distance and a winner
margin, and can return Unknown. Runtime pixel lookup uses a prebuilt 15-bit RGB555
table with 32,768 entries; ROI voting reduces sensitivity to glow, scale, and
cell-edge contamination.

`TetrioLayoutLocator` searches the client-image width using two candidate sources. A
vertical five-NEXT sequence derives its corresponding playfield. Independently, a
continuous lower edge can seed a grid-only candidate, which must prove the complete
1:2 frame, both outer boundaries, 10-column/20-row periodic support, and stronger
on-grid than half-cell control edges. It deduplicates overlapping candidates, preferring
observed NEXT geometry for the same board, then chooses the valid layout with the
smallest `Board.X`. Thus a NEXT-less left board can win, while a coloured five-item
column without a board and a border-only panel cannot. ROI coordinates and colour
thresholds are not user settings. Details are in
[REALTIME_VISION.md](REALTIME_VISION.md).

The recognizer re-runs this selection at a bounded 20 Hz cadence so same-resolution
scene changes can reveal a new left board without scanning the full image on every
capture. Large component buffers use `ArrayPool`, 4K input uses adaptive source-pixel
sampling, component/sequence counts are capped, and exact independent-grid checks are
limited to the strongest 64 lower-edge seeds with bounded line sampling. A geometry
change increments an atomic `LayoutRevision`; queued NEXT state, compact board evidence and
`TemporalBoardTracker` are revision-scoped. Switching boards clears old evidence and
emits one explicit `HistoryLost` before the new V1 lineage is seeded. Retry invalidates
the cached layout as well. A grid-only layout intentionally has zero NEXT slots, so queue
recognition fails closed while board sampling continues. It can establish/re-seed a
stable visible field and prove a unique garbage-only rise. Without a known piece or
input boundary, it cannot prove a placement-bearing transition; unresolved lineage
enters the existing bounded `HistoryLost` and stable-consensus recovery path.

Identity comparison accepts board X/Y refinement up to
`max(2 px, 2.0 * maxCellSize)` and cell-size drift up to
`max(0.75 px, 0.25 * maxCellSize)`. NEXT rectangles are excluded from identity,
so a NEXT-derived and grid-only refinement of the same field, or transient NEXT
animation, does not create a false player switch. A coherent full re-detection may
refresh the cached sampling rectangles without advancing `LayoutRevision`. A materially
different candidate must be found in three consecutive searches before a genuinely
separate side-by-side board advances the revision.

## Input boundary

The low-level hook is scoped as an input adapter, not a general key logger:

- only configured gameplay virtual keys are mapped to `GameAction`;
- events are accepted only while the selected TETR.IO HWND is the foreground window;
- characters, unknown keys, scan codes, injected input, and lower-integrity
  injected input are rejected;
- accepted Down/Up events use an ordered FIFO channel and are not coalesced.

Full capture frames intentionally use latest-only backpressure, while accepted input
events preserve order. Compact 10 x 20 evidence is retained before a full frame can be
dropped, because an intermediate post-lock board may be needed to reconnect visual
lineage. Dropping or reordering an input action would still corrupt the prediction.

## Confirmed-board reference derivation and parity

Board synchronization history and parity reference selection are different concerns.
The temporal tracker retains queue, input, raw-frame, placement, clear, and
`BoardRevision` lineage only to prove which settled board is authoritative. The parity
reference row is not historical state.

For every confirmed board, first select the lowest-surface axis, choosing the leftmost
column on a tie. If the axis is interior, scan `y = 39 -> 0` and select the first row
where both `occupied(axis - 1, y)` and `occupied(axis + 1, y)` are true. This detected
row `d` is the supported downward TSD's lower clear row; the actual reference is
`d + 2`, above both TSD clear rows. The scan uses `board.Height - 1 -> 0` in generic
code. A line clear does not move a retained parity reference: the same detection and
offset are applied to the confirmed post-collapse board.

An edge axis has no two in-board neighbours. An interior axis may also have no row where
both neighbours are occupied, or its highest detected row may have `d + 2 >= H`.
All three cases produce an unresolved reference rather than a row-zero or empty-range
fallback. The confirmed axis remains available, but LEFT/RIGHT parity and the
reference-row field are withheld. A known-empty Retry board is therefore also
reference-unresolved.

Mid-game attachment and `HistoryLost` do not require reconstructing a parity-reference
history. They still require authoritative board consensus. As soon as that board is
confirmed, the axis and reference are recalculated; parity is published immediately
when the neighbour-pair-plus-two rule resolves, otherwise the UI remains in
reference-wait while continuing to show the axis.

The complete formula is in [PARITY_SPEC.md](PARITY_SPEC.md).

## Failure and suspension behavior

- A minimized, closed, or invalid capture target stops the live stream with an error.
- A layout or colour sample that does not meet confidence/margin requirements is
  rejected rather than forced to a piece.
- An unexpected NEXT transition or tracker conflict enters recovery and waits for
  authoritative visual resynchronization.
- A board frame containing an unresolved moving/animation state is not promoted
  from a single ambiguous observation.
- A garbage-rise candidate that would discard an occupied cell above the visible
  20-row ceiling is rejected; hidden state is never fabricated from a cropped image.
- If the bounded legal search and retained raw evidence remain insufficient, the tracker
  emits `HistoryLost` after a finite failure window rather than waiting permanently.
  Three chronological frames must establish stable visual consensus before lineage is
  reseeded. While that board is unresolved, the UI exposes recovery and withholds axis,
  reference row, and parity.
- Once a stable board seed exists, its axis and downward-TSD reference two rows
  above the highest common adjacent-neighbour row are recalculated immediately.
  If that reference is absent or outside the board, the UI shows
  `盤面確定 / 基準段なし`: LEFT/RIGHT type and reference row remain `—`,
  while the confirmed-board axis is displayed. The main application has the dedicated
  normal-board reference-row field; the OBS overlay does not add a separate one.

## Extension points

### Garbage holes and rises

Visible standard garbage rows, their hole columns, and multi-row rises are already
classified and reconciled. `BoardSnapshot` retains 40 rows and `CellKind.Garbage`, but
the live image supplies only the lower visible 20; observing or otherwise proving cells
above that window remains an extension point. A future `GarbageHoleAxisSelector` (or
equivalent policy) can be introduced through `IAxisSelector`. Until then, garbage changes
the confirmed board but axis selection remains the existing deepest-surface,
leftmost-on-tie policy.

### Additional skins

Add an atlas layout/profile for skins whose seven colours remain separable. Keep
thresholds and sample regions in the visual profile, with fixtures for scale,
effects, and Unknown rejection. For skins that cannot be distinguished by colour
alone, add a shape/template or learned classifier behind the existing recognizer
boundary; Core and Tracking remain unchanged.

### Capture and rulesets

- Add a Windows Graphics Capture `IFrameSource` while retaining the current GDI
  implementation as a visible-client fallback.
- Supply room-specific 180° kick data through `IRotationKickProvider`.
- Extend HOLD-specific skin variants behind `IHoldRecognizer` while preserving the
  explicit Unknown/Empty/Piece boundary. CURRENT/active/ghost imaging is outside
  the HOLD7 scope; availability is never derived from pixel brightness.

## User-visible configuration

Normal settings include action-to-key bindings, the total-piece bound `1..7`,
LivePreview/ReviewBalanced/ReviewDeep, construction policy, and MITM/DB/heuristic
feature flags. Profile selection resolves actual defaults through `ForProfile`;
subsequent overrides are included in the context fingerprint and displayed telemetry.
These search controls are runtime settings, not a new persisted configuration file.
Capture target selection, layout, colour prototypes, confidence policy,
reconciliation, and T-Spin pivot/fill/roof regions remain automatic or profile-owned.
The [final implementation report](TSPIN_ANYTIME_IMPLEMENTATION_REPORT.md) lists
current defaults, phase commits, exactness boundaries, tests and changed files.

## Sources

- [TETR.IO Community Rules](https://tetr.io/about/rules/)
- [C#で画像認識を試してみる — Zenn](https://zenn.dev/csdotnet/articles/d4eab84d12b70f)
- [System.Threading.Channels — Microsoft Learn](https://learn.microsoft.com/en-us/dotnet/core/extensions/channels)
- [BitBlt function — Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/api/wingdi/nf-wingdi-bitblt)
- [SetWindowDisplayAffinity function — Microsoft Learn](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity)
- [パリティ追跡理論 入門 — ABABC](https://note.com/ababc_note/n/n61fe741ecc9d)
- [塗り方の定義とライン消去の扱い — Ogonek:Macron](https://note.com/ogonek_macron/n/n46e7a56372a3)
- [扱いたい操作とアフィン変換 — Ogonek:Macron](https://note.com/ogonek_macron/n/n16cb392cd1ab)
