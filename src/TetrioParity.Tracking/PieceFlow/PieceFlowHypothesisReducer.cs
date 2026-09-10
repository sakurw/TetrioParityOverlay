using TetrioParity.Core.Domain;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Pure dispatch and bounded consensus; no input is itself lock or HOLD evidence.</summary>
internal static class PieceFlowHypothesisReducer
{
    internal static ReplayState Apply(ReplayState state, Entry entry)
    {
        var changed = entry.Kind switch
        {
            PieceFlowEntryKind.Input => PieceFlowInputReducer.Apply(state, entry),
            PieceFlowEntryKind.Next => PieceFlowNextReducer.Apply(state, entry),
            PieceFlowEntryKind.Hold => PieceFlowHoldReducer.Apply(state, entry.Hold!),
            PieceFlowEntryKind.VisualCurrent => PieceFlowVisualCurrentReducer.Apply(state, entry),
            PieceFlowEntryKind.Lock => PieceFlowLockReducer.Apply(state, entry),
            PieceFlowEntryKind.InitialVisualState => PieceFlowHoldReducer.ConfirmInitial(
                state, entry.Timestamp, entry.VisualCurrentPiece),
            _ => state,
        };
        return Normalize(PieceFlowTransactionResolution.Resolve(Normalize(changed), entry.Timestamp));
    }

    internal static ReplayState Initial(bool knownEmptyHold) => new(
        [new Hypothesis { HoldSlot = knownEmptyHold ? HoldSlotState.Empty : HoldSlotState.Unknown }],
        null, long.MinValue);

    internal static bool StartsWith(ReadOnlySpan<CellKind> queue, ReadOnlySpan<CellKind> prefix) =>
        queue.Length >= prefix.Length && queue[..prefix.Length].SequenceEqual(prefix);

    internal static CellKind[] CommonQueue(IReadOnlyList<Hypothesis> values)
    {
        var first = values[0].Queue;
        var count = values.Min(value => value.Queue.Length);
        for (var index = 0; index < count; index++)
            if (values.Any(value => value.Queue[index] != first[index])) { count = index; break; }
        return first[..count];
    }

    internal static Hypothesis Advance(Hypothesis item, long id, long inputAt, long observedAt,
        bool isLock, bool confirmed, bool queueAcknowledged, bool authoritative = false)
    {
        var promoted = item.Queue.Length == 0 ? (CellKind?)null : item.Queue[0];
        var queue = item.Queue.Length == 0 ? [] : item.Queue[1..];
        var action = item.TurnHoldAction is { } used && used != ConfirmedHoldAction.None
            ? used : item.TurnStartKnown ? ConfirmedHoldAction.None : (ConfirmedHoldAction?)null;
        var token = new AdvanceToken(id, inputAt, observedAt, item.Current, promoted,
            item.TurnId, action, isLock, confirmed, authoritative, queueAcknowledged);
        var turnKnown = promoted is not null && !item.HoldUnknown && queue.Length > 0 &&
            (authoritative || item.Current is not null);
        return item with
        {
            Current = promoted, Queue = queue,
            Advances = [.. item.Advances.TakeLast(63), token],
            TurnId = isLock ? item.TurnId + 1 : item.TurnId,
            HoldAvailable = isLock || item.HoldAvailable,
            HoldAvailabilityKnown = isLock || item.HoldAvailabilityKnown,
            TurnStartKnown = isLock ? turnKnown : item.TurnStartKnown,
            TurnHoldAction = isLock ? turnKnown ? ConfirmedHoldAction.None : null : item.TurnHoldAction,
            LastLockAt = isLock && confirmed ? observedAt : item.LastLockAt,
            LastLockHoldAction = isLock && confirmed ? action : item.LastLockHoldAction,
        };
    }

    internal static Hypothesis ConfirmQueueAdvances(Hypothesis item, long captureAt)
    {
        var tokens = item.Advances.Select(token => token.QueueAcknowledged ? token : token with
        { Id = token.IsLock && !token.Authoritative ? captureAt : token.Id,
            InputAt = token.IsLock ? long.MinValue : token.InputAt,
            Confirmed = true, QueueAcknowledged = true, ObservedAt = token.Confirmed ? token.ObservedAt : captureAt }).ToArray();
        var newlyConfirmedLocks = item.Advances.Where(token => token.IsLock && !token.Confirmed).ToArray();
        var choices = item.HoldChoices.Select(choice => choice.Kind == HoldTransitionKind.StoreCurrentAndTakeNext &&
            tokens.Any(token => !token.IsLock && token.Id == choice.IntentId && token.Confirmed)
                ? choice with { Evidence = choice.Evidence | HoldTransactionEvidence.NextImage, ProvenAt = captureAt }
                : choice).ToArray();
        if (newlyConfirmedLocks.Length > 0)
            choices = CloseChoicesThrough(choices, newlyConfirmedLocks.Max(token => token.TurnId),
                HoldTransactionEvidence.NextImage, captureAt);
        return item with
        {
            Advances = tokens.Where(token => token.IsLock && !token.Authoritative || !token.QueueAcknowledged).ToArray(),
            HoldChoices = choices,
            LastLockAt = newlyConfirmedLocks.Length > 0 ? captureAt : item.LastLockAt,
            LastLockHoldAction = newlyConfirmedLocks.Length > 0 ? newlyConfirmedLocks[^1].HoldAction : item.LastLockHoldAction,
        };
    }

    internal static HoldChoice[] CloseChoicesThrough(HoldChoice[] choices, long turn,
        HoldTransactionEvidence evidence, long timestamp) => choices.Select(choice => choice.TurnId <= turn
            ? choice with { Closed = true, Evidence = choice.Evidence | evidence, ProvenAt = timestamp }
            : choice).ToArray();

    internal static ReplayState Normalize(ReplayState state)
    {
        var unique = state.Hypotheses.DistinctBy(Key).ToArray();
        if (unique.Length == 0) throw new InvalidOperationException("Piece-flow must retain an explicit unknown hypothesis.");
        if (unique.Length <= 32) return state with { Hypotheses = unique };
        var first = unique[0];
        var sameHoldSlot = unique.All(item => item.HoldSlot == first.HoldSlot);
        var collapsed = new Hypothesis
        {
            Current = unique.All(item => item.Current == first.Current) ? first.Current : null,
            Held = unique.All(item => item.Held == first.Held) ? first.Held : null,
            HoldSlot = sameHoldSlot ? first.HoldSlot : HoldSlotState.Unknown,
            Queue = CommonQueue(unique),
            TurnId = unique.Min(item => item.TurnId),
            LastLockAt = unique.Min(item => item.LastLockAt),
        };
        return state with { Hypotheses = [collapsed], InformationLost = true,
            HypothesisCollapses = state.HypothesisCollapses + 1 };
    }

    private static string Key(Hypothesis item) =>
        $"{item.Current}/{item.Held}/{item.HoldSlot}/{item.HoldAvailable}/{item.HoldAvailabilityKnown}/" +
        $"{string.Concat(item.Queue)}/{item.TurnId}/{item.TurnStartKnown}/{item.TurnHoldAction}/" +
        $"{item.LastLockAt}/{item.LastLockHoldAction}/{item.LastAuthoritativeLockHoldAction}/" +
        string.Join<AdvanceToken>(';', item.Advances) + "/" + string.Join<HoldChoice>(';', item.HoldChoices);
}
