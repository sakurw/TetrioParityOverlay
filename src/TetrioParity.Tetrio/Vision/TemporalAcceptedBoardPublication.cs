using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalHistoryRecovery;
using static TetrioParity.Tetrio.Vision.TemporalQueueHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalRenderedExtrasNormalizer;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the accepted board publication stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalAcceptedBoardPublication
{
    internal static TetrominoKind[] PendingKinds(TemporalBoardHistory state)
    {
        var count = state._ambiguousSyntheticLockCount > 0
            ? Math.Min(
                state._ambiguousSyntheticLockStartIndex + state._ambiguousSyntheticLockCount,
                state._pendingLocks.Count)
            : state._pendingLocks.Count;
        return state._pendingLocks
            .Take(count)
            .Select(static pending => pending.Kind)
            .ToArray();
    }

    internal static TemporalBoardResult AcceptReconciled(TemporalBoardHistory state,
        CellKind[] reconciled,
        CellKind[] raw,
        double quality,
        int[] clearedRows,
        int placementCount,
        long observedAtTicks,
        int garbageRowsAdded = 0,
        IReadOnlyList<VisualPlacementProvenance>? placementCandidates = null,
        bool allowCurrentEvidence = true)
    {
        if (placementCount <= 0 || placementCount > state._pendingLocks.Count)
        {
            throw new InvalidOperationException("The reconciled placement span is invalid.");
        }

        var parentRevision = state._boardRevision;
        var residualHypotheses = new List<AmbiguousQueueHypothesis>();
        var residualEvidenceAtTicks = state._ambiguousQueueEvidenceAtTicks;
        var residualConcretePrefixCount = 0;
        var concretePrefixCount = Math.Min(
            state._ambiguousConcretePrefixCount,
            state._pendingLocks.Count);
        if (state._ambiguousQueueWasMaterialized &&
            state._ambiguousSyntheticLockCount > 0)
        {
            var consumedHypothesisCount = placementCount - concretePrefixCount;
            foreach (var hypothesis in state._ambiguousQueueHypotheses)
            {
                if (consumedHypothesisCount >= 0 &&
                    hypothesis.NextCommitCount == consumedHypothesisCount)
                {
                    AddOrMergeQueueHypothesis(
                        residualHypotheses,
                        hypothesis.RemovePrefix(consumedHypothesisCount));
                }
            }
        }
        else if (state._ambiguousQueueEvidence &&
                 state._ambiguousSyntheticLockCount == 0 &&
                 placementCount <= concretePrefixCount)
        {
            foreach (var hypothesis in state._ambiguousQueueHypotheses)
            {
                AddOrMergeQueueHypothesis(
                    residualHypotheses,
                    hypothesis);
            }

            residualConcretePrefixCount = concretePrefixCount - placementCount;
        }

        ResetUnresolvedFailureTracking(state);
        ClearAmbiguousQueueHypotheses(state);
        state._accepted = reconciled;
        state._acceptedAtTicks = observedAtTicks;
        state._previousRaw = raw;
        var pendingLocksToRemove = placementCount;
        if (state._ambiguousSyntheticLockCount > 0)
        {
            var ambiguousGroupEnd = Math.Min(
                state._ambiguousSyntheticLockStartIndex + state._ambiguousSyntheticLockCount,
                state._pendingLocks.Count);
            for (var index = placementCount;
                 index < ambiguousGroupEnd;
                 index++)
            {
                var unusedTokenId = state._pendingLocks[index].InferenceTokenId;
                if (unusedTokenId > 0)
                {
                    state._inferredQueueJournal.RemoveAll(candidate =>
                        candidate.TokenId == unusedTokenId);
                }
            }

            pendingLocksToRemove = ambiguousGroupEnd;
        }

        state._pendingLocks.RemoveRange(0, pendingLocksToRemove);
        state._allowedAmbiguousPlacementCounts = [];
        state._ambiguousSyntheticLockCount = 0;
        state._ambiguousSyntheticLockStartIndex = 0;
        if (residualHypotheses.Any(static hypothesis => hypothesis.Kinds.Length > 0))
        {
            state._ambiguousConcretePrefixCount = residualConcretePrefixCount;
            ReplaceAmbiguousQueueHypotheses(state,
                residualHypotheses,
                residualEvidenceAtTicks);
        }

        state._transitionFrames = state._pendingLocks.Count > 0 ? 1 : 0;
        state._boardRevision += placementCount;
        var publishPlacementCandidates =
            placementCount == 1 && garbageRowsAdded == 0
                ? FreezePlacementCandidates(placementCandidates)
                : Array.Empty<VisualPlacementProvenance>();
        var currentKind = allowCurrentEvidence &&
                          TryResolveRenderedActiveGhostKind(
                              reconciled,
                              raw,
                              out var resolvedCurrent)
            ? resolvedCurrent
            : TetrominoKind.Unknown;
        if (currentKind != TetrominoKind.Unknown)
        {
            RememberPublishedCurrent(state, currentKind, state._observedRevision);
        }

        return new TemporalBoardResult(
            (CellKind[])reconciled.Clone(),
            quality,
            garbageRowsAdded > 0
                ? "placement-garbage-reconciled"
                : placementCount == 1
                ? "placement-reconciled"
                : "placement-sequence-reconciled",
            clearedRows,
            parentRevision,
            state._boardRevision,
            placementCount,
            observedAtTicks,
            garbageRowsAdded)
        {
            PlacementCandidates = publishPlacementCandidates,
            CurrentPieceKind = currentKind,
        };
    }

    internal static TemporalBoardResult AcceptGarbageRise(TemporalBoardHistory state,
        CellKind[] reconciled,
        CellKind[] raw,
        double quality,
        int garbageRowsAdded,
        long observedAtTicks,
        bool allowCurrentEvidence = true)
    {
        if (garbageRowsAdded <= 0)
        {
            throw new InvalidOperationException(
                "A garbage-only transition must add at least one row.");
        }

        var parentRevision = state._boardRevision;
        ResetUnresolvedFailureTracking(state);
        state._accepted = reconciled;
        state._acceptedAtTicks = observedAtTicks;
        state._previousRaw = raw;
        state._transitionFrames = state._pendingLocks.Count > 0 ? 1 : 0;
        state._boardRevision++;
        var currentKind = allowCurrentEvidence &&
                          TryResolveRenderedActiveGhostKind(
                              reconciled,
                              raw,
                              out var resolvedCurrent)
            ? resolvedCurrent
            : TetrominoKind.Unknown;
        if (currentKind != TetrominoKind.Unknown)
        {
            RememberPublishedCurrent(state, currentKind, state._observedRevision);
        }

        return new TemporalBoardResult(
            (CellKind[])reconciled.Clone(),
            quality,
            "garbage-rise-reconciled",
            [],
            parentRevision,
            state._boardRevision,
            PlacementCount: 0,
            observedAtTicks,
            garbageRowsAdded)
        {
            CurrentPieceKind = currentKind,
        };
    }

    internal static IReadOnlyList<VisualPlacementProvenance> FreezePlacementCandidates(
        IReadOnlyList<VisualPlacementProvenance>? candidates)
    {
        if (candidates is null || candidates.Count == 0)
        {
            return Array.Empty<VisualPlacementProvenance>();
        }

        return Array.AsReadOnly(candidates.ToArray());
    }

    internal static TemporalBoardResult? TryPublishCurrentPieceObservation(TemporalBoardHistory state,
        ReadOnlySpan<CellKind> raw,
        long queueRevision,
        long observedAtTicks)
    {
        if (state._accepted is null ||
            !TryResolveRenderedActiveGhostKind(
                state._accepted,
                raw,
                out var currentKind) ||
            (state._publishedCurrentKind == currentKind &&
             state._publishedCurrentQueueRevision == queueRevision))
        {
            return null;
        }

        RememberPublishedCurrent(state, currentKind, queueRevision);
        return new TemporalBoardResult(
            (CellKind[])state._accepted.Clone(),
            0.96,
            "current-piece-observed",
            [],
            state._boardRevision,
            state._boardRevision,
            PlacementCount: 0,
            ObservedAtTicks: observedAtTicks)
        {
            CurrentPieceKind = currentKind,
        };
    }

    internal static void RememberPublishedCurrent(TemporalBoardHistory state,
        TetrominoKind kind,
        long queueRevision)
    {
        state._publishedCurrentKind = kind;
        state._publishedCurrentQueueRevision = queueRevision;
    }

    internal static void ForgetPublishedCurrent(TemporalBoardHistory state)
    {
        state._publishedCurrentKind = TetrominoKind.Unknown;
        state._publishedCurrentQueueRevision = -1;
    }

}
