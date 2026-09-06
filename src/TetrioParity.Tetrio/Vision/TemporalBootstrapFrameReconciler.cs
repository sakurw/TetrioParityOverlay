using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalHistoryRecovery;
using static TetrioParity.Tetrio.Vision.TemporalQueueHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalBoundaryReconciler;
using static TetrioParity.Tetrio.Vision.TemporalAcceptedBoardPublication;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapHypotheses;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the bootstrap frame reconciler stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalBootstrapFrameReconciler
{
    internal static TemporalBoardResult? ObserveBootstrap(TemporalBoardHistory state, CellKind[] raw, long queueRevision, long frameTimestampTicks, TetrominoKind knownCurrentKind)
    {
            var wasHistoryRebootstrap = state._historyRebootstrap;
            CellKind[] initial;
            var consensusCurrentKind = TetrominoKind.Unknown;
            if (wasHistoryRebootstrap)
            {
                if (state._resetRebootstrapCandidateForCausalChange)
                {
                    state._rebootstrapCandidate = null;
                    state._rebootstrapHypotheses = null;
                    state._rebootstrapCandidateFrames = 0;
                    state._rebootstrapCurrentKind = TetrominoKind.Unknown;
                    state._rebootstrapCurrentKindConsistent = false;
                    state._rebootstrapCurrentMotionObserved = false;
                    state._resetRebootstrapCandidateForCausalChange = false;
                }

                // Compare locked-field candidates, not complete rendered frames.
                // The active piece and its aligned ghost can move every capture even
                // while the locked field is unchanged. Geometry normalization removes
                // that pair before the three-frame causal consensus is counted.
                initial = NormalizeHistoryCandidate(
                    raw,
                    out var frameCurrentKind,
                    out var unsupportedCurrentProven);
                var previousRaw = state._previousRaw;
                state._previousRaw = raw;
                var frameHypotheses = BuildBootstrapBoardHypotheses(
                    initial,
                    allowCollapsedCurrent: frameCurrentKind ==
                        TetrominoKind.Unknown,
                    currentKindFilter: UnsupportedCurrentMatchesHint(raw, knownCurrentKind)
                        ? knownCurrentKind : TetrominoKind.Unknown);
                var startsNewRenderedPairEpoch =
                    frameCurrentKind != TetrominoKind.Unknown &&
                    (!state._rebootstrapCurrentKindConsistent ||
                     frameCurrentKind != state._rebootstrapCurrentKind);
                var intersected = state._rebootstrapHypotheses is null ||
                                  startsNewRenderedPairEpoch
                    ? null
                    : IntersectBootstrapBoardHypotheses(
                        state._rebootstrapHypotheses,
                        frameHypotheses);
                if (intersected is { Count: > 0 })
                {
                    state._rebootstrapHypotheses = intersected;
                    state._rebootstrapCandidateFrames++;
                    state._rebootstrapCurrentMotionObserved |= unsupportedCurrentProven;
                    if (state._rebootstrapCurrentKindConsistent &&
                        frameCurrentKind == state._rebootstrapCurrentKind &&
                        previousRaw is not null &&
                        !previousRaw.AsSpan().SequenceEqual(raw))
                    {
                        // The normalized locked field stayed identical while
                        // rendered pixels moved. This temporal change proves
                        // that the stripped upper pose was not another stable
                        // locked tetromino.
                        state._rebootstrapCurrentMotionObserved = true;
                    }

                    if (!state._rebootstrapCurrentKindConsistent ||
                        frameCurrentKind == TetrominoKind.Unknown ||
                        frameCurrentKind != state._rebootstrapCurrentKind)
                    {
                        state._rebootstrapCurrentKind = TetrominoKind.Unknown;
                        state._rebootstrapCurrentKindConsistent = false;
                    }
                }
                else
                {
                    state._rebootstrapCandidate = initial;
                    state._rebootstrapHypotheses = frameHypotheses;
                    state._rebootstrapCandidateFrames = 1;
                    state._rebootstrapCurrentKind = frameCurrentKind;
                    state._rebootstrapCurrentKindConsistent =
                        frameCurrentKind != TetrominoKind.Unknown;
                    state._rebootstrapCurrentMotionObserved = unsupportedCurrentProven;
                }

                if (state._pendingLocks.Count > MaxRebootstrapPendingLocks)
                {
                    state._pendingLocks.RemoveRange(
                        0,
                        state._pendingLocks.Count - MaxRebootstrapPendingLocks);
                }

                if (state._rebootstrapCandidateFrames < RebootstrapConsensusFrames ||
                    state._rebootstrapHypotheses is not { Count: 1 })
                {
                    return null;
                }

                // Movement is unnecessary when the upper pose is separated by
                // a fully empty row: it cannot be locked terrain. Without that
                // structural proof, retain the original motion requirement.
                if (state._rebootstrapCurrentKindConsistent &&
                    !state._rebootstrapCurrentMotionObserved)
                {
                    return null;
                }

                var selectedBootstrap = state._rebootstrapHypotheses[0];
                if (selectedBootstrap.CurrentKindConsistent &&
                    !selectedBootstrap.MotionObserved)
                {
                    // A stationary four-cell grounded pose is equally compatible
                    // with locked terrain and an active piece whose ghost overlaps
                    // it. Never resolve that ambiguity by elapsed frame count.
                    return null;
                }

                initial = (CellKind[])selectedBootstrap.Cells.Clone();
                consensusCurrentKind = state._rebootstrapCurrentKindConsistent &&
                                       state._rebootstrapCurrentMotionObserved
                    ? state._rebootstrapCurrentKind
                    : selectedBootstrap.CurrentKindConsistent &&
                      selectedBootstrap.MotionObserved
                        ? selectedBootstrap.CurrentKind
                        : TetrominoKind.Unknown;
                state._pendingLocks.Clear();
                state._inferredQueueJournal.Clear();
                state._rawHistory.Clear();
                state._unacknowledgedLockInputs = 0;
                ClearAmbiguousQueueHypotheses(state);
                state._allowedAmbiguousPlacementCounts = [];
                state._ambiguousSyntheticLockCount = 0;
                state._ambiguousSyntheticLockStartIndex = 0;
                state._activeKind = TetrominoKind.Unknown;
                state._holdSlotState = TemporalHoldBoundaryHint.Unknown;
                state._queueInferenceArmed = true;
                ClearPendingFirstHold(state);
                state._historyRebootstrap = false;
                state._rebootstrapCandidate = null;
                state._rebootstrapHypotheses = null;
                state._rebootstrapCandidateFrames = 0;
                state._rebootstrapCurrentKind = TetrominoKind.Unknown;
                state._rebootstrapCurrentKindConsistent = false;
                state._rebootstrapCurrentMotionObserved = false;
                state._resetRebootstrapCandidateForCausalChange = false;
                ResetUnresolvedFailureTracking(state);
            }
            else
            {
                if (state._previousRaw is null)
                {
                    state._previousRaw = raw;
                    return null;
                }

                // Normalize the same exact active/ghost proof on both seed
                // frames before intersecting them. Otherwise an unmoved ghost
                // is stable across both captures and can be mistaken for locked
                // terrain, which also prevents CURRENT from being recovered.
                var previousNormalized = NormalizeHistoryCandidate(
                    state._previousRaw,
                    out var previousCurrentKind,
                    out var previousUnsupportedProven);
                var currentNormalized = NormalizeHistoryCandidate(
                    raw,
                    out var currentFrameKind,
                    out var currentUnsupportedProven);

                var currentWasProvedByMotion =
                    previousCurrentKind != TetrominoKind.Unknown &&
                    previousCurrentKind == currentFrameKind &&
                    previousNormalized.AsSpan().SequenceEqual(currentNormalized) &&
                    ((previousUnsupportedProven && currentUnsupportedProven) ||
                     !state._previousRaw.AsSpan().SequenceEqual(raw));
                if ((previousCurrentKind != TetrominoKind.Unknown ||
                     currentFrameKind != TetrominoKind.Unknown) &&
                    !currentWasProvedByMotion)
                {
                    // Repeated identical pixels cannot distinguish a rendered
                    // active/ghost pair from two stable locked shapes. Keep
                    // waiting instead of deleting cells from the seed board.
                    state._previousRaw = raw;
                    return null;
                }

                if (currentWasProvedByMotion)
                {
                    initial = IntersectStableCells(
                        previousNormalized,
                        currentNormalized);
                }
                else if (!TryResolveBootstrapBoardConsensus(
                             previousNormalized,
                             currentNormalized,
                             out initial,
                             out var collapsedCurrentKind))
                {
                    state._previousRaw = raw;
                    return null;
                }
                else if (collapsedCurrentKind != TetrominoKind.Unknown)
                {
                    consensusCurrentKind = collapsedCurrentKind;
                }

                StripObviousFloatingTetromino(initial);
                state._previousRaw = raw;
                if (currentWasProvedByMotion)
                {
                    consensusCurrentKind = currentFrameKind;
                }
            }

            state._accepted = initial;
            state._acceptedAtTicks = frameTimestampTicks;
            state._transitionFrames = state._pendingLocks.Count > 0 ? 1 : 0;
            var parentRevision = state._boardRevision;
            state._boardRevision++;
            RememberPublishedCurrent(state, consensusCurrentKind, queueRevision);
            return new TemporalBoardResult(
                (CellKind[])initial.Clone(),
                wasHistoryRebootstrap ? 0.72 : 0.82,
                wasHistoryRebootstrap
                    ? "history-resync-consensus"
                    : "initial-consensus",
                [],
                parentRevision,
                state._boardRevision,
                PlacementCount: 0,
                ObservedAtTicks: frameTimestampTicks)
            {
                CurrentPieceKind = consensusCurrentKind,
            };
    }
}
