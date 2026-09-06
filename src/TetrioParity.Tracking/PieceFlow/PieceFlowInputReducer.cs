using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using static TetrioParity.Tracking.PieceFlow.PieceFlowHypothesisReducer;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Inputs create ignored/accepted expectations, never confirmed game transitions.</summary>
internal static class PieceFlowInputReducer
{
    internal static ReplayState Apply(ReplayState state, Entry entry)
    {
        var input = entry.Input!;
        var (keys, createsIntent) = PieceFlowPhysicalKeys.Apply(state.Keys, input);
        state = state with { Keys = keys };
        if (!createsIntent)
            return input.Transition == KeyTransition.Down
                ? state with { RepeatSuppressions = state.RepeatSuppressions + 1 } : state;
        if (input.Action == GameAction.HardDrop) return HardDrop(state, entry);

        var before = Before(state.Hypotheses);
        var alternatives = new List<Hypothesis>();
        var expectations = new List<HoldTransitionExpectation>();
        foreach (var item in state.Hypotheses)
        {
            var forbidden = item.HoldAvailabilityKnown && !item.HoldAvailable;
            var ignored = item with { HoldChoices = [.. item.HoldChoices,
                new(entry.Sequence, HoldTransitionKind.Ignored, input.TimestampTicks, item.TurnId,
                    Closed: forbidden)] };
            alternatives.Add(ignored);
            expectations.Add(Expectation(HoldTransitionKind.Ignored, ignored));
            if (forbidden) continue;

            if (item.HoldSlot is HoldSlotState.Unknown or HoldSlotState.Empty)
            {
                var stored = item with { Held = item.Current, HoldSlot = HoldSlotState.Occupied };
                stored = Advance(stored, entry.Sequence, input.TimestampTicks, long.MinValue,
                    isLock: false, confirmed: false, queueAcknowledged: false) with
                {
                    HoldAvailable = false, HoldAvailabilityKnown = true,
                    TurnHoldAction = ConfirmedHoldAction.StoreCurrentAndTakeNext,
                    HoldChoices = [.. item.HoldChoices,
                        new(entry.Sequence, HoldTransitionKind.StoreCurrentAndTakeNext, input.TimestampTicks, item.TurnId)],
                };
                if (!PieceFlowEventOrdering.IsBeforeInput(state.NextAt, state.NextCompletedAt, input.TimestampTicks))
                    stored = stored with { Current = null };
                alternatives.Add(stored);
                expectations.Add(Expectation(HoldTransitionKind.StoreCurrentAndTakeNext, stored));
            }
            if (item.HoldSlot is HoldSlotState.Unknown or HoldSlotState.Occupied)
            {
                var swapped = item with
                {
                    Current = item.Held, Held = item.Current, HoldSlot = HoldSlotState.Occupied,
                    HoldAvailable = false, HoldAvailabilityKnown = true,
                    TurnHoldAction = ConfirmedHoldAction.SwapKnownPiece,
                    HoldChoices = [.. item.HoldChoices,
                        new(entry.Sequence, HoldTransitionKind.SwapKnownPiece, input.TimestampTicks, item.TurnId)],
                };
                alternatives.Add(swapped);
                expectations.Add(Expectation(HoldTransitionKind.SwapKnownPiece, swapped));
            }
        }

        var transaction = new PendingHoldTransaction(entry.Sequence, input.PhysicalPressId,
            input.TimestampTicks, state.GameEpoch, before.TurnId, before,
            state.Phase != GameEpochPhase.Playing, HoldTransactionStatus.StillPending,
            HoldTransactionEvidence.None, input.TimestampTicks)
        {
            ExpectedTransitions = expectations.DistinctBy(item =>
                (item.Kind, item.Current, item.Held, item.HoldKnowledge, string.Concat(item.Next))).ToArray(),
        };
        var discardedPending = state.Transactions.Length >= 64 && !state.Transactions[0].IsClosed;
        var transactions = state.Transactions.TakeLast(63).Append(transaction).ToArray();
        var retained = transactions.Select(item => item.IntentId).ToHashSet();
        return state with
        {
            Hypotheses = alternatives.Select(item => item with
                { HoldChoices = item.HoldChoices.Where(choice => retained.Contains(choice.IntentId)).ToArray() }).ToArray(),
            Transactions = transactions, InformationLost = state.InformationLost || discardedPending,
        };
    }

    private static ReplayState HardDrop(ReplayState state, Entry entry)
    {
        if (state.Phase == GameEpochPhase.OutsideGame) return state;
        // An explicit lock at this exact event time already accounts for the
        // input, unlike an equal-time capture which cannot prove its execution.
        if (state.LastAuthoritativeLockAt == entry.Timestamp) return state;
        var alternatives = new List<Hypothesis>();
        foreach (var item in state.Hypotheses)
        {
            alternatives.Add(item);
            alternatives.Add(Advance(item, entry.Sequence, entry.Timestamp, long.MinValue,
                isLock: true, confirmed: false, queueAcknowledged: false));
        }
        return state with { Hypotheses = alternatives.ToArray() };
    }

    private static HoldTransactionBefore Before(Hypothesis[] hypotheses)
    {
        var first = hypotheses[0];
        var current = hypotheses.All(item => item.Current == first.Current) ? first.Current : null;
        var knownHold = hypotheses.All(item => !item.HoldUnknown && item.Held == first.Held && item.HoldSlot == first.HoldSlot);
        return new(current, knownHold ? first.Held : null,
            knownHold ? first.HoldSlot == HoldSlotState.Empty ? PieceFlowHoldKnowledge.Empty : PieceFlowHoldKnowledge.Piece
                : PieceFlowHoldKnowledge.Unknown,
            hypotheses.All(item => item.HoldAvailabilityKnown && item.HoldAvailable),
            hypotheses.Min(item => item.TurnId)) { Next = CommonQueue(hypotheses) };
    }

    private static HoldTransitionExpectation Expectation(HoldTransitionKind kind, Hypothesis item) =>
        new(kind, item.Current, item.Held, item.HoldUnknown ? PieceFlowHoldKnowledge.Unknown
            : item.HoldSlot == HoldSlotState.Empty ? PieceFlowHoldKnowledge.Empty : PieceFlowHoldKnowledge.Piece)
        { Next = item.Queue };
}
