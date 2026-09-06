using static TetrioParity.Tracking.PieceFlow.PieceFlowHypothesisReducer;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Reconciles every supported queue explanation, including ignored-input natural locks.</summary>
internal static class PieceFlowNextReducer
{
    internal static ReplayState Apply(ReplayState state, Entry entry)
    {
        var observation = entry.Next!;
        var incoming = observation.Pieces.ToArray();
        if (state.ObservedNext is null)
        {
            // A first post-HOLD queue is not its pre-HOLD queue. In particular,
            // its head cannot identify the already spawned CURRENT.
            return state with
            {
                Hypotheses = state.Hypotheses.Select(item => item with
                {
                    Queue = incoming,
                    Advances = item.Advances.Select(token => !token.IsLock && token.PromotedPiece is null
                        ? token with { QueueAcknowledged = true } : token).ToArray(),
                }).ToArray(),
                ObservedNext = incoming, NextAt = entry.Timestamp,
                NextCompletedAt = observation.CaptureCompletedAtTicks,
            };
        }

        var previousImage = incoming.SequenceEqual(state.ObservedNext);
        var supported = new List<Hypothesis>();
        var provesLock = false;
        foreach (var item in state.Hypotheses)
        {
            var pending = item.Advances.Where(token => !token.QueueAcknowledged).ToArray();
            if (pending.Length > 0 && (previousImage || pending.Any(token =>
                token.InputAt != long.MinValue && !PieceFlowEventOrdering.IsAfterInput(entry.Timestamp, token.InputAt))))
            {
                supported.Add(item);
                continue;
            }
            if (item.Queue.Length > 0 && StartsWith(incoming, item.Queue))
            {
                var confirmed = ConfirmQueueAdvances(item, entry.Timestamp) with { Queue = incoming };
                provesLock |= item.Advances.Any(token => token.IsLock && !token.Confirmed);
                supported.Add(confirmed);
            }
            if (previousImage) continue;
            for (var shift = 1; shift <= item.Queue.Length - 2; shift++)
            {
                if (!StartsWith(incoming, item.Queue.AsSpan(shift))) continue;
                var advanced = ConfirmQueueAdvances(item, entry.Timestamp);
                for (var index = 0; index < shift; index++)
                {
                    var beforeTurn = advanced.TurnId;
                    advanced = Advance(advanced, entry.Timestamp, long.MinValue,
                        entry.Timestamp, isLock: true, confirmed: true, queueAcknowledged: true);
                    advanced = advanced with { HoldChoices = CloseChoicesThrough(advanced.HoldChoices,
                        beforeTurn, HoldTransactionEvidence.NextImage, entry.Timestamp) };
                }
                supported.Add(advanced with { Queue = incoming });
                provesLock = true;
            }
        }
        var lost = supported.Count == 0;
        if (lost)
        {
            supported.AddRange(state.Hypotheses.Select(item => item with
            {
                Current = null, Queue = incoming, HoldAvailable = false, HoldAvailabilityKnown = false,
                TurnStartKnown = false, TurnHoldAction = null,
                Advances = item.Advances.Where(token => token.Confirmed && token.IsLock).ToArray(),
            }));
        }
        var changed = state with
        {
            Hypotheses = supported.ToArray(), ObservedNext = incoming, NextAt = entry.Timestamp,
            NextCompletedAt = observation.CaptureCompletedAtTicks,
            InformationLost = state.InformationLost || lost,
            Phase = lost ? GameEpochPhase.Recovering : provesLock ? GameEpochPhase.Playing : state.Phase,
        };
        // HOLD and NEXT may share one capture. Revisit its content after the
        // queue establishes whether an expected transition already occurred.
        return state.LastHold is { } hold && hold.TimestampTicks >= entry.Timestamp
            ? PieceFlowHoldReducer.Apply(changed, hold) : changed;
    }
}
