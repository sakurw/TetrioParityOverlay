namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Publishes only unanimous facts and the common queue prefix.</summary>
internal static class PieceFlowSnapshotProjector
{
    internal static CausalPieceFlowSnapshot Project(ReplayState state, int bufferedEvents, long timestamp)
    {
        var hypotheses = state.Hypotheses;
        var first = hypotheses[0];
        var current = hypotheses.All(item => item.Current == first.Current) ? first.Current : null;
        var holdKnown = hypotheses.All(item => !item.HoldUnknown && item.Held == first.Held && item.HoldSlot == first.HoldSlot);
        var availabilityKnown = hypotheses.All(item => item.HoldAvailabilityKnown && item.HoldAvailable == first.HoldAvailable);
        var queue = PieceFlowHypothesisReducer.CommonQueue(hypotheses);
        var unresolved = state.Transactions.Where(item => !item.IsClosed).ToArray();
        var pendingLock = hypotheses.Any(item => item.Advances.Any(token => token.IsLock && !token.Confirmed));
        var awaiting = pendingLock || unresolved.Length > 0 ||
            hypotheses.Any(item => item.Advances.Any(token => !token.QueueAcknowledged));
        var action = state.LastAuthoritativeLockRevision > 0
            ? first.LastAuthoritativeLockHoldAction : first.LastLockHoldAction;
        if (hypotheses.Any(item => (state.LastAuthoritativeLockRevision > 0
            ? item.LastAuthoritativeLockHoldAction : item.LastLockHoldAction) != action)) action = null;
        return new(current, holdKnown ? first.Held : null, !holdKnown,
            availabilityKnown && first.HoldAvailable, Array.AsReadOnly(queue), awaiting,
            state.NextAt, hypotheses.Min(item => item.LastLockAt), hypotheses.Length, bufferedEvents, timestamp)
        {
            GameEpoch = state.GameEpoch, SessionId = state.SessionId, LayoutRevision = state.LayoutRevision,
            TurnId = hypotheses.Min(item => item.TurnId), EpochPhase = state.Phase,
            HoldKnowledge = !holdKnown ? PieceFlowHoldKnowledge.Unknown : first.HoldSlot == HoldSlotState.Empty
                ? PieceFlowHoldKnowledge.Empty : PieceFlowHoldKnowledge.Piece,
            HoldAvailabilityKnown = availabilityKnown, HasPendingLockIntent = pendingLock,
            RecentHoldTransactions = state.Transactions, UnresolvedHoldTransactions = unresolved,
            LastLockHoldAction = action, LastAuthoritativeLockRevision = state.LastAuthoritativeLockRevision,
            LastAuthoritativeLockAtTicks = state.LastAuthoritativeLockAt,
            Freshness = new(state.NextAt, state.LastHold?.TimestampTicks ?? long.MinValue,
                state.LastAuthoritativeLockAt, state.InitialVisualAt),
            Certainty = state.InformationLost ? PieceFlowCertainty.InformationLost
                : current is not null && holdKnown && queue.Length > 0 && availabilityKnown && !awaiting && state.Phase == GameEpochPhase.Playing
                    ? PieceFlowCertainty.Confirmed : hypotheses.Length > 1 || unresolved.Length > 0
                        ? PieceFlowCertainty.Ambiguous : PieceFlowCertainty.Unknown,
        };
    }
}
