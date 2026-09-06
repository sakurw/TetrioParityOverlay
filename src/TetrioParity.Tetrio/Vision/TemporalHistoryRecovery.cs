using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalQueueHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalBoundaryReconciler;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapNormalizer;
using static TetrioParity.Tetrio.Vision.TemporalBootstrapHypotheses;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the history recovery stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalHistoryRecovery
{
    internal static bool ShouldEnterHistoryRebootstrap(TemporalBoardHistory state, long frameTimestampTicks)
    {
        if (state._unresolvedFrames == 0)
        {
            state._firstUnresolvedAtTicks = frameTimestampTicks;
        }

        state._unresolvedFrames++;
        var requiredFrames = state._pendingLocks.Count > MaxRecoveryDepth
            ? 2
            : MaxUnresolvedFramesBeforeRebootstrap;
        if (state._unresolvedFrames < requiredFrames)
        {
            return false;
        }

        if (frameTimestampTicks <= 0 || state._firstUnresolvedAtTicks <= 0)
        {
            return true;
        }

        return frameTimestampTicks - state._firstUnresolvedAtTicks >=
               MinimumUnresolvedDurationTicks;
    }

    internal static TemporalBoardResult EnterHistoryRebootstrap(TemporalBoardHistory state,
        CellKind[] raw,
        long frameTimestampTicks)
    {
        if (state._accepted is null)
        {
            throw new InvalidOperationException(
                "History rebootstrap requires an accepted parent board.");
        }

        var previousBoard = (CellKind[])state._accepted.Clone();
        var previousRevision = state._boardRevision;
        state._accepted = null;
        state._previousRaw = raw;
        state._boardRevision = 0;
        state._historyRebootstrap = true;
        state._rebootstrapCandidate = NormalizeHistoryCandidate(
            raw,
            out state._rebootstrapCurrentKind,
            out state._rebootstrapCurrentMotionObserved);
        state._rebootstrapHypotheses = BuildBootstrapBoardHypotheses(
            state._rebootstrapCandidate,
            allowCollapsedCurrent: state._rebootstrapCurrentKind ==
                TetrominoKind.Unknown);
        state._rebootstrapCurrentKindConsistent =
            state._rebootstrapCurrentKind != TetrominoKind.Unknown;
        state._rebootstrapCandidateFrames = 1;
        state._resetRebootstrapCandidateForCausalChange = false;
        // These boundaries belong to the lost lineage and are already reflected in
        // the visual state used for reseeding. Clear them now so only later inputs
        // can participate in the new lineage.
        state._pendingLocks.Clear();
        state._inferredQueueJournal.Clear();
        state._rawHistory.Clear();
        state._unacknowledgedLockInputs = 0;
        state._activeKind = TetrominoKind.Unknown;
        ClearAmbiguousQueueHypotheses(state);
        state._allowedAmbiguousPlacementCounts = [];
        state._ambiguousSyntheticLockCount = 0;
        state._ambiguousSyntheticLockStartIndex = 0;
        ClearPendingFirstHold(state);
        ResetUnresolvedFailureTracking(state);
        return new TemporalBoardResult(
            previousBoard,
            0,
            "history-lost",
            [],
            previousRevision,
            previousRevision,
            PlacementCount: 0,
            ObservedAtTicks: frameTimestampTicks);
    }

    internal static TemporalBoardResult EnterHiddenRowsLost(TemporalBoardHistory state, long frameTimestampTicks)
    {
        if (state._accepted is null)
        {
            throw new InvalidOperationException(
                "Hidden-row loss requires an accepted parent board.");
        }

        state._hiddenRowsUnrecoverable = true;
        state._pendingLocks.Clear();
        state._inferredQueueJournal.Clear();
        state._rawHistory.Clear();
        state._unacknowledgedLockInputs = 0;
        state._activeKind = TetrominoKind.Unknown;
        ClearAmbiguousQueueHypotheses(state);
        state._allowedAmbiguousPlacementCounts = [];
        state._ambiguousSyntheticLockCount = 0;
        state._ambiguousSyntheticLockStartIndex = 0;
        ClearPendingFirstHold(state);
        ResetUnresolvedFailureTracking(state);
        return new TemporalBoardResult(
            (CellKind[])state._accepted.Clone(),
            0,
            "history-lost-hidden-rows",
            [],
            state._boardRevision,
            state._boardRevision,
            PlacementCount: 0,
            ObservedAtTicks: frameTimestampTicks);
    }

    internal static void ResetUnresolvedFailureTracking(TemporalBoardHistory state)
    {
        state._unresolvedFrames = 0;
        state._firstUnresolvedAtTicks = long.MinValue;
        state._persistentUnresolvedAdditions = null;
    }

    internal static int TrackPersistentUnresolvedAdditions(TemporalBoardHistory state,
        ReadOnlySpan<CellKind> accepted,
        ReadOnlySpan<CellKind> raw)
    {
        if (state._persistentUnresolvedAdditions is null)
        {
            state._persistentUnresolvedAdditions = new CellKind[CellCount];
            for (var index = 0; index < CellCount; index++)
            {
                if (accepted[index] == CellKind.Empty && raw[index] != CellKind.Empty)
                {
                    state._persistentUnresolvedAdditions[index] = raw[index];
                }
            }
        }
        else
        {
            for (var index = 0; index < CellCount; index++)
            {
                if (state._persistentUnresolvedAdditions[index] != raw[index] ||
                    accepted[index] != CellKind.Empty)
                {
                    state._persistentUnresolvedAdditions[index] = CellKind.Empty;
                }
            }
        }

        return state._persistentUnresolvedAdditions.Count(static cell =>
            cell != CellKind.Empty);
    }
}
