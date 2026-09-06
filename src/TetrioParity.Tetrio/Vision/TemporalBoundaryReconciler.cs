using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalBoardLimits;
using static TetrioParity.Tetrio.Vision.TemporalQueueHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalAcceptedBoardPublication;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the boundary reconciler stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalBoundaryReconciler
{
    internal static void ProcessBoundary(TemporalBoardHistory state, VisualBoundaryEvent boundary)
    {
        if (boundary.Id > 0 && !state._seenBoundaryIds.Add(boundary.Id))
        {
            return;
        }

        if (boundary.Hint is VisualBoundaryHint.Lock or VisualBoundaryHint.Hold)
        {
            // CURRENT can change without a visible queue-epoch change (notably
            // an occupied HOLD, including same-kind swaps). Allow the first
            // post-boundary exact frame to be published again. The consumer''s
            // CURRENT not-before timestamp rejects any pre-boundary capture.
            ForgetPublishedCurrent(state);
        }

        if (boundary.Hint == VisualBoundaryHint.Lock)
        {
            state._queueInferenceArmed = true;
        }

        if (TryMergeDelayedInputIntoInference(state, boundary))
        {
            return;
        }

        if (TryApplyDelayedBoundaryToAmbiguousHypotheses(state, boundary))
        {
            return;
        }

        switch (boundary.Hint)
        {
            case VisualBoundaryHint.Lock:
                state._activeKindOverriddenByHold = false;
                state._pendingLocks.Add(new PendingLockBoundary(
                    state._activeKind,
                    boundary.Id,
                    boundary.TimestampTicks,
                    InferenceTokenId: 0));
                state._unacknowledgedLockInputs++;
                state._activeKind = PromotedPiece(
                    state._lastQueue,
                    state._unacknowledgedLockInputs);
                if (state._historyRebootstrap)
                {
                    state._resetRebootstrapCandidateForCausalChange = true;
                }
                else
                {
                    state._previousRaw = null;
                }

                state._transitionFrames = 0;
                break;
            case VisualBoundaryHint.Hold:
                if (state._holdSlotState != TemporalHoldBoundaryHint.Occupied)
                {
                    state._pendingFirstHoldTimestampTicks = boundary.TimestampTicks;
                    state._pendingFirstHoldWasKnownEmpty =
                        state._holdSlotState == TemporalHoldBoundaryHint.Empty;
                }

                // After any successful HOLD input the slot is occupied, whether or
                // not this first use consumed NEXT.
                state._holdSlotState = TemporalHoldBoundaryHint.Occupied;
                state._activeKind = TetrominoKind.Unknown;
                state._activeKindOverriddenByHold = true;
                state._previousRaw = null;
                state._transitionFrames = 0;
                break;
        }
    }

    internal static bool TryMergeDelayedInputIntoInference(TemporalBoardHistory state, VisualBoundaryEvent boundary)
    {
        if (boundary.TimestampTicks <= 0 ||
            boundary.Hint is not (VisualBoundaryHint.Lock or VisualBoundaryHint.Hold))
        {
            return false;
        }

        // An occupied HOLD consumes no NEXT entry. It must not steal the queue
        // inference token belonging to a later lock whose callback arrived late.
        if (boundary.Hint == VisualBoundaryHint.Hold &&
            state._holdSlotState == TemporalHoldBoundaryHint.Occupied)
        {
            return false;
        }

        var inference = state._inferredQueueJournal.FirstOrDefault(candidate =>
            !candidate.IsMatched &&
            candidate.FrameTimestampTicks > 0 &&
            boundary.TimestampTicks <= candidate.FrameTimestampTicks);
        if (inference is null)
        {
            return false;
        }

        if (boundary.Hint == VisualBoundaryHint.Hold &&
            state._holdSlotState == TemporalHoldBoundaryHint.Unknown &&
            inference.FrameTimestampTicks - boundary.TimestampTicks >
            UnknownHoldQueueWindowTicks)
        {
            // After live attach/history recovery, an arbitrarily old HOLD callback
            // must not cancel a later queue-derived lock.
            return false;
        }

        inference.IsMatched = true;
        var pendingIndex = state._pendingLocks.FindIndex(
            pending => pending.InferenceTokenId == inference.TokenId);
        if (boundary.Hint == VisualBoundaryHint.Hold)
        {
            if (pendingIndex >= 0)
            {
                state._pendingLocks.RemoveAt(pendingIndex);
                state._transitionFrames = state._pendingLocks.Count > 0 ? 1 : 0;
            }

            state._holdSlotState = TemporalHoldBoundaryHint.Occupied;
            ClearPendingFirstHold(state);
            state._activeKind = TetrominoKind.Unknown;
            state._activeKindOverriddenByHold = true;
            return true;
        }

        if (pendingIndex >= 0)
        {
            var pending = state._pendingLocks[pendingIndex];
            state._pendingLocks[pendingIndex] = pending with
            {
                InputBoundaryId = boundary.Id,
                BoundaryTimestampTicks = boundary.TimestampTicks,
            };
        }

        // The queue token may already have been visually committed. Keeping its
        // tombstone in this journal prevents the delayed callback from appending a
        // phantom second placement.
        return true;
    }

    internal static bool PendingFirstHoldCanExplain(TemporalBoardHistory state, long frameTimestampTicks)
    {
        if (state._pendingFirstHoldTimestampTicks == long.MinValue)
        {
            return false;
        }

        if (state._pendingFirstHoldWasKnownEmpty ||
            frameTimestampTicks <= 0 ||
            state._pendingFirstHoldTimestampTicks <= 0)
        {
            return true;
        }

        return frameTimestampTicks >= state._pendingFirstHoldTimestampTicks &&
               frameTimestampTicks - state._pendingFirstHoldTimestampTicks <=
               UnknownHoldQueueWindowTicks;
    }

    internal static void ClearPendingFirstHold(TemporalBoardHistory state)
    {
        state._pendingFirstHoldTimestampTicks = long.MinValue;
        state._pendingFirstHoldWasKnownEmpty = false;
    }
    internal static void AddInferredQueueBoundary(TemporalBoardHistory state,
        long frameTimestampTicks,
        TetrominoKind kind = TetrominoKind.Unknown) =>
        AddInferredQueueBoundaryAt(state,
            state._pendingLocks.Count,
            frameTimestampTicks,
            kind);

    internal static void AddInferredQueueBoundaryAt(TemporalBoardHistory state,
        int pendingIndex,
        long frameTimestampTicks,
        TetrominoKind kind)
    {
        var token = new InferredQueueBoundary(
            ++state._nextInferenceTokenId,
            frameTimestampTicks);
        state._inferredQueueJournal.Add(token);
        state._pendingLocks.Insert(
            Math.Clamp(pendingIndex, 0, state._pendingLocks.Count),
            new PendingLockBoundary(
                kind,
                InputBoundaryId: 0,
                BoundaryTimestampTicks: frameTimestampTicks,
                token.TokenId));

        while (state._inferredQueueJournal.Count > MaxInferenceJournalEntries)
        {
            state._inferredQueueJournal.RemoveAt(0);
        }
    }

    internal static int[] FindQueueShiftDistances(
        ReadOnlySpan<TetrominoKind> previous,
        ReadOnlySpan<TetrominoKind> current)
    {
        var comparableLength = Math.Min(previous.Length, current.Length);
        var distances = new List<int>();
        for (var distance = 1; distance < comparableLength; distance++)
        {
            var overlapLength = comparableLength - distance;
            if (previous.Slice(distance, overlapLength)
                .SequenceEqual(current[..overlapLength]))
            {
                distances.Add(distance);
            }
        }

        return distances.ToArray();
    }

    internal static TetrominoKind PromotedPiece(
        ReadOnlySpan<TetrominoKind> previousQueue,
        int shiftDistance)
    {
        var index = shiftDistance - 1;
        return (uint)index < previousQueue.Length
            ? previousQueue[index]
            : TetrominoKind.Unknown;
    }

}
