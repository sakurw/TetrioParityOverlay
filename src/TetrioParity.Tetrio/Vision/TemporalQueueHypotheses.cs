using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoundaryReconciler;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the queue hypotheses stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalQueueHypotheses
{
    internal static List<AmbiguousQueueHypothesis> BuildQueueRemainderHypotheses(TemporalBoardHistory state,
        IReadOnlyList<int> shiftCandidates,
        long frameTimestampTicks,
        out int consumedAcknowledgements,
        out bool clearPendingHold,
        out bool holdExplainedShift,
        out bool holdOffsetIsAmbiguous)
    {
        var result = new List<AmbiguousQueueHypothesis>();
        var acknowledgedLocks = state._unacknowledgedLockInputs;
        var pendingHoldCanExplain = PendingFirstHoldCanExplain(state, frameTimestampTicks);
        var pendingHoldWasKnownEmpty =
            pendingHoldCanExplain && state._pendingFirstHoldWasKnownEmpty;
        var addedEmptyHoldHypothesis = false;
        var addedOccupiedHoldHypothesis = false;

        foreach (var distance in shiftCandidates)
        {
            if (distance < acknowledgedLocks)
            {
                continue;
            }

            var remaining = distance - acknowledgedLocks;
            if (!pendingHoldCanExplain)
            {
                AddOrMergeQueueHypothesis(
                    result,
                    CreateQueueRemainderHypothesis(state,
                        remaining,
                        acknowledgedLocks,
                        frameTimestampTicks));
                continue;
            }

            if (!pendingHoldWasKnownEmpty && shiftCandidates.Count > 1)
            {
                AddOrMergeQueueHypothesis(
                    result,
                    CreateQueueRemainderHypothesis(state,
                        remaining,
                        acknowledgedLocks,
                        frameTimestampTicks));
                addedOccupiedHoldHypothesis = true;
            }

            if (remaining > 0)
            {
                AddOrMergeQueueHypothesis(
                    result,
                    CreateQueueRemainderHypothesis(state,
                        remaining - 1,
                        acknowledgedLocks + 1,
                        frameTimestampTicks));
                addedEmptyHoldHypothesis = true;
            }
        }

        consumedAcknowledgements = result.Count > 0 ? acknowledgedLocks : 0;
        clearPendingHold = result.Count > 0 && pendingHoldCanExplain;
        holdExplainedShift = addedEmptyHoldHypothesis;
        holdOffsetIsAmbiguous =
            addedEmptyHoldHypothesis && addedOccupiedHoldHypothesis;
        return result;
    }

    internal static AmbiguousQueueHypothesis CreateQueueRemainderHypothesis(TemporalBoardHistory state,
        int count,
        int consumedQueueShiftOffset,
        long frameTimestampTicks)
    {
        var kinds = new TetrominoKind[count];
        for (var index = 0; index < count; index++)
        {
            kinds[index] = InferredQueueRemainderKind(state,
                index,
                consumedQueueShiftOffset,
                forceUnknown: false);
        }

        return new AmbiguousQueueHypothesis(
            kinds,
            Enumerable.Repeat(frameTimestampTicks, count).ToArray(),
            new bool[count]);
    }

    internal static void AddOrMergeQueueHypothesis(
        ICollection<AmbiguousQueueHypothesis> target,
        AmbiguousQueueHypothesis hypothesis)
    {
        var existing = target.FirstOrDefault(candidate =>
            candidate.Kinds.Length == hypothesis.Kinds.Length &&
            candidate.SegmentObservedAtTicks.AsSpan().SequenceEqual(
                hypothesis.SegmentObservedAtTicks) &&
            candidate.ExplicitLocks.AsSpan().SequenceEqual(
                hypothesis.ExplicitLocks));
        if (existing is null)
        {
            target.Add(hypothesis.Clone());
            return;
        }

        for (var index = 0; index < existing.Kinds.Length; index++)
        {
            if (existing.Kinds[index] != hypothesis.Kinds[index])
            {
                existing.Kinds[index] = TetrominoKind.Unknown;
            }
        }
    }

    internal static void ReplaceAmbiguousQueueHypotheses(TemporalBoardHistory state,
        IReadOnlyCollection<AmbiguousQueueHypothesis> hypotheses,
        long frameTimestampTicks)
    {
        state._ambiguousQueueHypotheses.Clear();
        foreach (var hypothesis in hypotheses)
        {
            AddOrMergeQueueHypothesis(
                state._ambiguousQueueHypotheses,
                hypothesis);
        }

        state._ambiguousQueueEvidenceAtTicks = frameTimestampTicks;
        RefreshAmbiguousQueueProjection(state);
    }

    internal static void AccumulateAmbiguousQueueHypotheses(TemporalBoardHistory state,
        IReadOnlyCollection<AmbiguousQueueHypothesis> next,
        long frameTimestampTicks)
    {
        var accumulated = new List<AmbiguousQueueHypothesis>();
        foreach (var previous in state._ambiguousQueueHypotheses)
        {
            foreach (var current in next)
            {
                AddOrMergeQueueHypothesis(
                    accumulated,
                    AmbiguousQueueHypothesis.Concat(previous, current));
            }
        }

        ReplaceAmbiguousQueueHypotheses(state, accumulated, frameTimestampTicks);
    }

    internal static void FoldAcknowledgedFutureLocksIntoAmbiguity(TemporalBoardHistory state, int acknowledgedLocks)
    {
        var suffixStart = Math.Clamp(
            state._ambiguousConcretePrefixCount,
            0,
            state._pendingLocks.Count);
        var foldCount = Math.Min(
            acknowledgedLocks,
            state._pendingLocks.Count - suffixStart);
        if (foldCount <= 0)
        {
            return;
        }

        var future = state._pendingLocks
            .Skip(suffixStart)
            .Take(foldCount)
            .ToArray();
        var folded = new List<AmbiguousQueueHypothesis>();
        foreach (var hypothesis in state._ambiguousQueueHypotheses)
        {
            var futureHypothesis = new AmbiguousQueueHypothesis(
                future.Select(static pending => pending.Kind).ToArray(),
                future.Select(static pending => pending.BoundaryTimestampTicks).ToArray(),
                Enumerable.Repeat(true, future.Length).ToArray());
            AddOrMergeQueueHypothesis(
                folded,
                AmbiguousQueueHypothesis.Concat(hypothesis, futureHypothesis));
        }

        for (var index = suffixStart; index < suffixStart + foldCount; index++)
        {
            var tokenId = state._pendingLocks[index].InferenceTokenId;
            if (tokenId > 0)
            {
                state._inferredQueueJournal.RemoveAll(candidate =>
                    candidate.TokenId == tokenId);
            }
        }

        state._pendingLocks.RemoveRange(suffixStart, foldCount);
        ReplaceAmbiguousQueueHypotheses(state,
            folded,
            state._ambiguousQueueEvidenceAtTicks);
    }

    internal static void RefreshAmbiguousQueueProjection(TemporalBoardHistory state)
    {
        state._ambiguousQueueEvidence = state._ambiguousQueueHypotheses.Count > 0;
        state._ambiguousQueueShiftCandidates = state._ambiguousQueueHypotheses
            .Select(static hypothesis => hypothesis.NextCommitCount)
            .Distinct()
            .Order()
            .ToArray();
        if (state._ambiguousQueueHypotheses.Count == 0)
        {
            state._ambiguousQueueLockedKinds = [];
            state._ambiguousQueueLockedAtTicks = [];
            return;
        }

        var maximumCount = state._ambiguousQueueShiftCandidates.Max();
        var commonKinds = new TetrominoKind[maximumCount];
        var latestObservedAtTicks = new long[maximumCount];
        for (var index = 0; index < maximumCount; index++)
        {
            var first = true;
            var common = TetrominoKind.Unknown;
            foreach (var hypothesis in state._ambiguousQueueHypotheses)
            {
                if (index >= hypothesis.NextCommitCount)
                {
                    continue;
                }

                latestObservedAtTicks[index] = Math.Max(
                    latestObservedAtTicks[index],
                    hypothesis.SegmentObservedAtTicks[index]);
                if (first)
                {
                    common = hypothesis.Kinds[index];
                    first = false;
                }
                else if (common != hypothesis.Kinds[index])
                {
                    common = TetrominoKind.Unknown;
                }
            }

            commonKinds[index] = common;
        }

        state._ambiguousQueueLockedKinds = commonKinds;
        state._ambiguousQueueLockedAtTicks = latestObservedAtTicks;
    }

    internal static void ClearAmbiguousQueueHypotheses(TemporalBoardHistory state)
    {
        state._ambiguousQueueHypotheses.Clear();
        state._ambiguousQueueEvidenceAtTicks = long.MinValue;
        state._ambiguousConcretePrefixCount = 0;
        state._ambiguousQueueWasMaterialized = false;
        state._ambiguousQueueEvidence = false;
        state._ambiguousQueueShiftCandidates = [];
        state._ambiguousQueueLockedKinds = [];
        state._ambiguousQueueLockedAtTicks = [];
    }

    internal static void RollbackAmbiguousSyntheticLocks(TemporalBoardHistory state)
    {
        if (state._ambiguousSyntheticLockCount <= 0)
        {
            return;
        }

        var start = Math.Clamp(
            state._ambiguousSyntheticLockStartIndex,
            0,
            state._pendingLocks.Count);
        var count = Math.Min(
            state._ambiguousSyntheticLockCount,
            state._pendingLocks.Count - start);
        for (var index = start; index < start + count; index++)
        {
            var tokenId = state._pendingLocks[index].InferenceTokenId;
            if (tokenId > 0)
            {
                state._inferredQueueJournal.RemoveAll(candidate =>
                    candidate.TokenId == tokenId);
            }
        }

        if (count > 0)
        {
            state._pendingLocks.RemoveRange(start, count);
        }

        state._allowedAmbiguousPlacementCounts = [];
        state._ambiguousSyntheticLockCount = 0;
        state._ambiguousSyntheticLockStartIndex = 0;
        state._transitionFrames = state._pendingLocks.Count > 0 ? 1 : 0;
        RefreshAmbiguousQueueProjection(state);
    }

    internal static bool TryApplyDelayedBoundaryToAmbiguousHypotheses(TemporalBoardHistory state,
        VisualBoundaryEvent boundary)
    {
        if (state._ambiguousQueueHypotheses.Count == 0 ||
            boundary.TimestampTicks <= 0 ||
            state._ambiguousQueueEvidenceAtTicks <= 0 ||
            boundary.TimestampTicks > state._ambiguousQueueEvidenceAtTicks)
        {
            return false;
        }

        if (boundary.Hint == VisualBoundaryHint.Lock)
        {
            var claimed = new List<AmbiguousQueueHypothesis>();
            foreach (var hypothesis in state._ambiguousQueueHypotheses)
            {
                var targetIndex = hypothesis.FindDelayedBoundaryIndex(
                    boundary.TimestampTicks);
                if (targetIndex < 0)
                {
                    continue;
                }

                var updated = hypothesis.Clone();
                updated.ExplicitLocks[targetIndex] = true;
                AddOrMergeQueueHypothesis(claimed, updated);
            }

            if (claimed.Count == 0)
            {
                return false;
            }

            ReplaceAmbiguousQueueHypotheses(state,
                claimed,
                state._ambiguousQueueEvidenceAtTicks);
            state._activeKind = TetrominoKind.Unknown;
            state._activeKindOverriddenByHold = false;
            state._previousRaw = null;
            state._transitionFrames = 0;
            if (state._historyRebootstrap)
            {
                state._resetRebootstrapCandidateForCausalChange = true;
            }

            return true;
        }

        if (boundary.Hint != VisualBoundaryHint.Hold ||
            state._holdSlotState == TemporalHoldBoundaryHint.Occupied)
        {
            return false;
        }

        var holdResidual = new List<AmbiguousQueueHypothesis>();
        foreach (var hypothesis in state._ambiguousQueueHypotheses)
        {
            if (state._holdSlotState == TemporalHoldBoundaryHint.Unknown)
            {
                AddOrMergeQueueHypothesis(holdResidual, hypothesis);
            }

            var targetIndex = hypothesis.FindDelayedBoundaryIndex(
                boundary.TimestampTicks);
            if (targetIndex >= 0)
            {
                AddOrMergeQueueHypothesis(
                    holdResidual,
                    hypothesis.RemoveAt(targetIndex));
            }
        }

        if (holdResidual.Count == 0)
        {
            return false;
        }

        ReplaceAmbiguousQueueHypotheses(state,
            holdResidual,
            state._ambiguousQueueEvidenceAtTicks);
        state._holdSlotState = TemporalHoldBoundaryHint.Occupied;
        ClearPendingFirstHold(state);
        state._activeKind = TetrominoKind.Unknown;
        state._activeKindOverriddenByHold = true;
        state._previousRaw = null;
        state._transitionFrames = 0;
        return true;
    }
    internal static TetrominoKind InferredQueueRemainderKind(TemporalBoardHistory state,
        int remainderIndex,
        int consumedQueueShiftOffset,
        bool forceUnknown)
    {
        if (forceUnknown)
        {
            return TetrominoKind.Unknown;
        }

        var previousQueueIndex = consumedQueueShiftOffset + remainderIndex - 1;
        if ((uint)previousQueueIndex < state._lastQueue.Length)
        {
            return state._lastQueue[previousQueueIndex];
        }

        return remainderIndex == 0
            ? state._activeKind
            : TetrominoKind.Unknown;
    }
}
