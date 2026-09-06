using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Vision;
using static TetrioParity.Tetrio.Vision.TemporalQueueHypotheses;
using static TetrioParity.Tetrio.Vision.TemporalBoundaryReconciler;

namespace TetrioParity.Tetrio.Vision;

/// <summary>Owns the queue frame reconciler stage without publishing authoritative piece-flow state.</summary>
internal static class TemporalQueueFrameReconciler
{
    internal static void ReconcileQueueFrame(TemporalBoardHistory state, ReadOnlySpan<TetrominoKind> queue, long queueRevision, IReadOnlyList<VisualBoundaryEvent> boundaryEvents, long frameTimestampTicks)
    {
        var revisionChanged = queueRevision != state._observedRevision;
        if (state._ambiguousSyntheticLockCount > 0 &&
            (revisionChanged || boundaryEvents.Count > 0))
        {
            RollbackAmbiguousSyntheticLocks(state);
        }

        foreach (var boundary in boundaryEvents)
        {
            ProcessBoundary(state, boundary);
        }

        if (revisionChanged)
        {
            var establishesQueueBaseline = state._lastQueue.Length == 0 && queue.Length > 0;
            var shiftCandidates = FindQueueShiftDistances(state._lastQueue, queue);
            var shiftDistance = shiftCandidates.Length == 1 ? shiftCandidates[0] : 0;
            if (establishesQueueBaseline)
            {
                // The first visible queue may already be post-lock (notably when a
                // Retry first lock was recovered with NEXT quarantined). Its older
                // lock intents are represented by this baseline and must not remain
                // as permanent acknowledgement debt.
                state._unacknowledgedLockInputs = 0;
                ClearPendingFirstHold(state);
                state._activeKind = TetrominoKind.Unknown;
                ClearAmbiguousQueueHypotheses(state);
            }
            else
            {
                var queueHypotheses = BuildQueueRemainderHypotheses(state,
                    shiftCandidates,
                    frameTimestampTicks,
                    out var consumedAcknowledgements,
                    out var clearPendingHold,
                    out var holdExplainedShift,
                    out var holdOffsetIsAmbiguous);
                if (queueHypotheses.Count > 0)
                {
                    if (state._ambiguousQueueHypotheses.Count > 0 &&
                        consumedAcknowledgements > 0)
                    {
                        FoldAcknowledgedFutureLocksIntoAmbiguity(state,
                            consumedAcknowledgements);
                    }

                    state._unacknowledgedLockInputs -= consumedAcknowledgements;
                    if (clearPendingHold)
                    {
                        ClearPendingFirstHold(state);
                    }

                    if (state._queueInferenceArmed)
                    {
                        if (state._ambiguousQueueHypotheses.Count > 0)
                        {
                            AccumulateAmbiguousQueueHypotheses(state,
                                queueHypotheses,
                                frameTimestampTicks);
                        }
                        else if (queueHypotheses.Count == 1)
                        {
                            var hypothesis = queueHypotheses.Single();
                            for (var index = 0; index < hypothesis.Kinds.Length; index++)
                            {
                                AddInferredQueueBoundary(state,
                                    frameTimestampTicks,
                                    hypothesis.Kinds[index]);
                            }
                        }
                        else
                        {
                            state._ambiguousConcretePrefixCount = state._pendingLocks.Count;
                            state._ambiguousQueueWasMaterialized = false;
                            ReplaceAmbiguousQueueHypotheses(state,
                                queueHypotheses,
                                frameTimestampTicks);
                        }
                    }
                }

                if (shiftCandidates.Length == 1 &&
                    shiftDistance > 0 &&
                    state._queueInferenceArmed &&
                    (!state._activeKindOverriddenByHold || holdExplainedShift) &&
                    !holdOffsetIsAmbiguous)
                {
                    state._activeKind = PromotedPiece(state._lastQueue, shiftDistance);
                }
                else if (state._lastQueue.Length > 0 &&
                         !state._lastQueue.AsSpan().SequenceEqual(queue))
                {
                    state._activeKind = TetrominoKind.Unknown;
                }
            }
            if (state._historyRebootstrap &&
                !establishesQueueBaseline &&
                !state._lastQueue.AsSpan().SequenceEqual(queue))
            {
                state._resetRebootstrapCandidateForCausalChange = true;
            }

            state._observedRevision = queueRevision;
            state._activeKindOverriddenByHold = false;
            if (!state._historyRebootstrap)
            {
                state._previousRaw = null;
            }

            state._transitionFrames = 0;
        }

        state._lastQueue = queue.ToArray();

    }
}
