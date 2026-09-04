# T-Spin recognition pipeline

This document describes the implemented live-recognition path. It separates
what the pixels prove, what the configured movement rules prove, and what the
input/replay evidence proves. A geometrically plausible placement is never
promoted to a confirmed T-Spin merely because it clears one, two, or three
lines.

## Decision flow

```text
authoritative visual lock boundary
  -> retain every board-synchronization placement candidate
  -> resolve each candidate's final four cells to a visual pose
  -> enumerate spawn-reachable locks once per distinct before-board/profile
  -> reconcile input/replay evidence against that candidate and exact kick edge
  -> classify Full/Mini with the configured spin-rule profile
  -> evaluate the actual before/after/cleared-row terrain per candidate
  -> reduce spin consensus and frame-independent terrain quality separately
```

The final four visible cells are authoritative for rotation and origin. Input
state is corroborating maneuver evidence, not a substitute for the visual pose.
The board-sync candidate collection is preserved even if spin reachability
cannot be proved.

## Recognition strength

| Candidate status | Meaning |
| --- | --- |
| `ConfirmedFull` / `ConfirmedMini` | Candidate pose, exact profile-qualified final rotation edge, spawn reachability, and the spin-rule result agree. |
| `RotationEndReachable` | The shared reachability search proves that the visual lock can end with a legal rotation, but the observed final player action is unavailable or cannot be reconciled. This is not a confirmed T-Spin. |
| `GeometryOnly` | The corner/pose rule is spin-shaped, but no spawn-reachable final rotation edge was proved. This is not a confirmed T-Spin. |
| `Ambiguous` | Pose or boundary evidence is insufficient. |
| `NotSpin` | The rule evaluator rejects the placement, or authoritative input says that the last successful action was not a rotation. |
| `UnsupportedRule` | The configured movement or spin profile contains a value/capability the recognizer cannot represent. The candidate parity probe remains inspectable, but the event cannot be confirmed as a spin. |

The evidence source is reported independently:
`InputReconciled`, `ReplayMetadata`, `VisualTrajectory`,
`GeometryAndReachability`, `GeometryOnly`, or `Missing`.

An input/replay rotation is reconciled only when all of the following agree:

- final rotation and final origin;
- directed from/to rotation;
- kick offset, overall attempt index, and direct-test-excluded ordinal;
- configured movement-profile ID;
- one legal incoming edge at the visual final pose;
- the same edge in the spawn-reachable lock enumeration.

Adapter evidence is additionally wrapped in a lock-context envelope. Its
`SessionId`, parent board revision, board revision, lock generation, and visual
timestamp must all exactly match the candidate currently being committed. A
stale same-pose claim is rejected just like any other stale claim. The raw
claim plus both claimed and expected contexts remain available as
candidate-local diagnostic evidence, but are never promoted to trusted
`SpinEvidence`.

A stale internal `RotationEndOrigin` caused by unmodelled gravity is rebased to
the visual final origin only when the remaining complete edge evidence passes
all of those checks. A wrong `FinalOrigin`, incomplete legacy kick tuple,
foreign profile, or unreachable edge becomes missing/mismatched evidence; it
never becomes a negative rotation and never confirms a spin. Conversely,
`LastSuccessfulActionWasRotation == false` is an explicit lock-global
non-rotation claim and remains `NotSpin`.

Manual horizontal movement and manual soft drop after a rotation clear the
final-rotation claim. Internal hard-drop descent alone does not.

## Visual active/ghost exclusion

Visual lock recovery may omit rendered cells that belong to the next active
piece, but only under these canonical rules:

- zero extra cells: accepted;
- four extra cells: the active kind must be known and all four cells must
  exactly cover one legal pose of that kind;
- eight extra cells at a lock boundary: the current active kind must be known,
  all cells must form two complete disjoint poses of that piece with the same
  rotation and x origin, the upper pose must be the active pose, and the lower
  pose must equal its exact hard-drop landing on the candidate structural
  board;
- every other mask, including arbitrary same-colour four-cell noise or an
  unknown active/ghost pair, fails closed and waits for another causal frame.

Grounded active pieces are allowed; no spawn-height assumption is used. These
rules prevent the active/ghost render from entering committed terrain without
silently deleting arbitrary coloured pixels. A pair that is indistinguishable
from stable same-colour locked shapes is retained until temporal/queue evidence
can separate the hypotheses; it is not removed from a single ambiguous frame.

## Candidate-specific parity and quality

Terrain transition evaluation uses each candidate's actual:

- before board;
- after board;
- final four cells;
- actual cleared-row set;
- event frame, with an optional caller-supplied known axis.

It is independent of Full/Mini classification. A missing input action can
therefore retain an exact parity recount while spin status remains only
`RotationEndReachable` or `GeometryOnly`. An explicit non-rotation T clear is
not emitted as T-Spin terrain telemetry.

If candidates do not share one raw event frame, their individual
`ParityTransition` results remain available. If all candidate post-event
recounts have the same frame-independent quality, consensus reports
`QualityConfirmed`; if qualities differ it reports `Conditional`. Any
`Invalid` recount fails closed as `Unknown`. Quality is reduced over every
retained board candidate, not only the spin-eligible subset; therefore a mixed
T/non-T or otherwise excluded hypothesis makes aggregate raw state and quality
`Conditional`. A post-board well selected by heuristics is never substituted
for a known event axis.

Zero-line spins are classified by spin recognition but remain outside the
one-to-three-line terminal terrain event path.

## Stages and structured reasons

`TSpinRecognitionTelemetry` always reports the last completed aggregate stage:

- `LockBoundaryObserved`;
- `PlacementReconstructed`;
- `PoseResolved`;
- `ReachabilityChecked`;
- `RotationEvidenceReconciled`;
- `SpinRuleEvaluated`;
- `TerrainTransitionEvaluated`.

The normal candidate path completes terrain evaluation even when the spin
strength is uncertain, because parity and spin are separate branches. A
boundary without placement provenance stops at `LockBoundaryObserved`.

Stable reasons include missing provenance, multi-placement batches, garbage
combined with a lock, missing/mismatched rotation evidence, foreign movement
profiles, stale evidence context, unsupported spin profiles, static
unreachability, mixed candidate kinds/statuses, history loss, fixed-well
scope/frame ambiguity, and event recount mismatch. Rejected claims preserve
their candidate-local reason and context instead of degrading to a generic
missing-input reason. Diagnostics never contain raw key strings.

## Configured profiles

Live defaults are explicit:

- movement: `MovementRuleProfile.TetrioSrsPlus`;
- spin classification: `SpinRuleProfile.TetrioAllMiniPlus`.

Both are constructor-injectable and their IDs are included in recognition
telemetry. A movement provider must explicitly opt into TETR.IO recognition;
matching an arbitrary provider type or reusing a familiar ID is insufficient.
Built-in SRS variants additionally validate their enum value and ID/provider
pair. Upgrade checks match a qualified from/to transition, offset, ordinal, and
movement profile; a bare `KickIndex == 4` is not accepted. The Core evaluator
returns an explicit `UnsupportedRule` evaluation status for invalid enum values
or malformed upgrade rules, separate from an evaluated `NotSpin`. The same
evaluator supports the repository's Mini-only profile and explicitly capable
custom movement providers.

Runtime room-rule discovery and UI selection are not implemented. Evidence from
a different movement profile therefore stays unconfirmed. In particular, a
180-degree claim is accepted only when its exact edge exists in the configured
kick table and the final pose is reachable under that same profile.

## Chapter 11 compliance and regression map

| Audit item | Implemented behavior | Executing regression(s) |
| --- | --- | --- |
| 11.1 Input evidence absent | Reachability/geometry strength is reported without falsely confirming Full; parity is still evaluated. Explicit non-rotation remains an authoritative `NotSpin` with `InputReconciled` source. | `ReplaySpinWithoutInputEvidenceUsesReachabilityStrength`; `NonSpinTClearsAreIneligible`; `VisualOnlyLockAcceptsCandidateScopedReplayEvidence` |
| 11.2 Visual pose transport | Candidate and locked transition retain/rederive rotation, origin, pivot, confidence, and four cells; cells are cross-checked. | `BoardPlacementCandidateTransportTests`; `TstPublishesCompleteImmutablePlacementProvenance`; `VisualTssCandidateFlowsThroughUnifiedEngine` |
| 11.3 Candidate evidence reconciliation | One evidence claim is matched independently to each visual pose and exact qualified edge. Provider claims require exact session/parent-revision/revision/generation/timestamp context; rejected raw claims and claimed/expected contexts remain diagnostic-only. | `CandidateSpecificInputEvidenceIsNotCopiedAcrossVisualAlternatives`; `ConsecutiveTPredictionsRetainGenerationSpecificEvidence`; `ExternalEvidenceRequiresExactFreshContext`; `RejectedCandidateEvidenceReasonsReachAnalyzer` |
| 11.4 Candidate partition/consensus | Every retained candidate receives its own status and parity result; mixed hypotheses produce conditional consensus rather than disappearing. | `MixedCandidatesAreClassifiedIndividually`; `EveryCandidateIsAnalyzedInBothPasses`; `ConsensusIsIndependentOfCandidateOrder` |
| 11.5 Shared SRS reachability | Spawn-reachable pose and legal final-rotation edges qualify spin strength; board-sync candidates remain retained. Enumeration is cached per distinct before board. | Core `shared reachability rejects a sealed static SRS pose`; `EveryCandidateIsAnalyzedInBothPasses` records one enumeration for two candidates; `UnsafeVisualCandidatesFailClosed` |
| 11.6 Hard-drop/gravity drift | Internal hard-drop distance preserves the rotation edge; exact visual reconciliation safely rebases stale rotation-end origin. Real manual movement/soft drop clears it. A spawn-reachable overhung TST proves the full commit-to-three-line path. | `TSpinInputEvidence`; `HighRotateHardDropEvidenceRebasesToReachableVisualEdge`; `HighRotateHardDropTstRemainsConfirmedEndToEnd`; `PartialMismatchAndWrongProfileEvidenceNeverConfirm` |
| 11.7 Visual lock boundary/adapters | Natural and visual-only legal transitions are first-class boundaries. Candidate-scoped replay/trajectory providers can supply evidence. Missing input is not a negative action. | `VisualTransitionsCommitBeforeLateInputCallbacks`; `NaturalVisualLockDoesNotStealLaterHardDrop`; `VisualOnlyLockAcceptsCandidateScopedReplayEvidence` |
| 11.8 Mini upgrade ordering | The profile evaluator is authoritative; external `IsMini` is comparison-only. A qualified fifth test may upgrade Mini to Full. | `MiniClassificationRequiresExactFifthKick`; Core `qualified fifth test promotes Mini to Full` |
| 11.9 Rule profiles | Movement and spin profiles are injected and identified in telemetry. Recognition requires explicit movement capability; invalid enums/malformed upgrades fail with `UnsupportedRule`. Upgrades require the full qualified edge and foreign-profile evidence cannot confirm. | Core `SRS profiles expose correct 180 tests`, `wrong profile or offset cannot promote Mini`, `all-mini plus keeps official immobility fallback`, `invalid spin profile values fail closed`; `UnsupportedProfilesFailClosed`; `UnsupportedGateMovementProfileNeverTrustsEvidence`; `PartialMismatchAndWrongProfileEvidenceNeverConfirm` |
| 11.10 Spin/parity separation | Candidate terrain evaluation runs independently of Full/Mini certainty; invalid recount still fails closed. All retained candidates constrain aggregate quality even when some are not spin-eligible. | `ReplaySpinWithoutInputEvidenceUsesReachabilityStrength`; `EveryCandidateIsAnalyzedInBothPasses`; `MixedCandidatesAreClassifiedIndividually`; `UnsafeProbeReturnsUnknownWithoutSelectingAnotherCandidate` |
| 11.11 Zero clear | Spin recognition runs for zero clears; terminal terrain telemetry stays limited to actual one-to-three-line clears. | `ZeroClearRecognitionIsIndependentFromTerminalParity` |
| 11.12 Batch/garbage reasons | Opaque multi-placement and lock-plus-garbage boundaries remain fail-closed and publish structured reasons/lineage counts. | `MixedGarbageAndMultiPlacementSuppressPlacementEvidence`; `IneligibleCommitKindsAndEmptyCandidateListsReturnNull` |
| 11.13 Floor known axis | The analyzer accepts `expectedAxisColumn`; a known floor-level axis is validated and no arbitrary leftmost axis is invented. | `ReplaySpinWithoutInputEvidenceUsesReachabilityStrength`; Core `known axis resolves floor-level fixed well without overriding contradictions` |
| 11.14 Candidate frames/quality | Candidate frames and recounts remain separate. Equal quality confirms quality without a shared raw frame; differing quality or any retained excluded hypothesis is conditional. | `CandidateSpecificFramesUseQualityConsensus`; `MixedCandidatesAreClassifiedIndividually`; Core `placement consensus rejects different target frames` |

Additional active/ghost regressions are
`SameColorConsecutiveLockKeepsCanonicalActiveGhostPairOutOfBoard`,
`OneRowWrongGhostFailsClosed`,
`PureGarbageRiseRejectsOneRowWrongGhost`,
`StableSameColorLockedShapesAreNotRemovedAsGhosts`,
`NonTetrominoFourCellExtrasFailClosed`, and
`HardDropThenOccupiedHoldWithUnknownActiveWaitsForCanonicalFrame`.

## Remaining fail-closed boundaries

- `ICandidateSpinEvidenceProvider` is the extension point; production replay
  metadata and active-trajectory adapters are not yet supplied.
- Runtime room movement/spin-profile detection is not available.
- Hidden rows that cannot be proven from visible history require recovery or
  re-seeding; they are not guessed.
- A multi-placement batch or a lock combined with garbage is diagnosed but not
  forcibly decomposed into a synthetic single placement.
- Frame sampling can still miss an entire lock boundary. Session/revision and
  generation checks prevent stale evidence from being attached, but they
  cannot reconstruct pixels that were never observed.
