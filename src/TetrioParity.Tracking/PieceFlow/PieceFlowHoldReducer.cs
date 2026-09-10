using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Visual HOLD content constrains alternatives; unchanged content alone does not reject a pending input.</summary>
internal static class PieceFlowHoldReducer
{
    internal static ReplayState Apply(ReplayState state, HoldObservation observation)
    {
        if (observation.State == HoldVisualState.Unknown) return state;
        var supported = new List<Hypothesis>();
        var unexplainedChange = false;
        var anyMatches = state.Hypotheses.Any(item => Matches(item, observation));
        foreach (var item in state.Hypotheses)
        {
            var pending = item.HoldChoices.LastOrDefault(choice =>
                state.Transactions.Any(value => value.IntentId == choice.IntentId && !value.IsClosed) &&
                PieceFlowEventOrdering.IsAfterInput(observation.TimestampTicks, choice.InputAt));
            var transaction = pending is null ? null : state.Transactions.FirstOrDefault(value => value.IntentId == pending.IntentId);
            var matches = Matches(item, observation);
            if (!matches && pending is not null && pending.Kind != HoldTransitionKind.Ignored &&
                transaction is not null && MatchesBefore(transaction.Before, observation) &&
                (pending.Evidence == HoldTransactionEvidence.None || pending.ProvenAt > observation.TimestampTicks))
            {
                // The accepted expectation may not have executed at this capture.
                // This is not a timeout and also covers same-kind swaps.
                supported.Add(item);
                continue;
            }
            if (!matches && pending is not null) continue;
            if (!matches && anyMatches) continue;

            var updated = Bind(item, observation);
            if (!matches && item.HoldSlot != HoldSlotState.Unknown)
            {
                unexplainedChange = true;
                updated = updated with { Current = null, HoldAvailabilityKnown = false,
                    HoldAvailable = false, TurnStartKnown = false, TurnHoldAction = null };
            }
            if (pending is not null && pending.Kind != HoldTransitionKind.Ignored && transaction is not null &&
                (!MatchesBefore(transaction.Before, observation) || pending.Evidence != HoldTransactionEvidence.None))
            {
                updated = updated with
                {
                    HoldChoices = updated.HoldChoices.Select(choice => choice.IntentId == pending.IntentId
                        ? choice with { Evidence = choice.Evidence | HoldTransactionEvidence.HoldImage,
                            ProvenAt = observation.TimestampTicks } : choice).ToArray(),
                    Advances = updated.Advances.Select(token => !token.IsLock && token.Id == pending.IntentId
                        ? token with { Confirmed = true, ObservedAt = observation.TimestampTicks } : token).ToArray(),
                };
            }
            supported.Add(updated);
        }
        if (supported.Count == 0)
        {
            // Contradictory captures cannot justify selecting an arbitrary old
            // alternative. Retain the directly visible HOLD, lose CURRENT.
            supported.AddRange(state.Hypotheses.Select(item => Bind(item, observation) with
                { Current = null, HoldAvailabilityKnown = false, HoldAvailable = false,
                    TurnStartKnown = false, TurnHoldAction = null }));
            unexplainedChange = true;
        }
        return state with { Hypotheses = supported.ToArray(), LastHold = observation,
            InformationLost = state.InformationLost || unexplainedChange };
    }

    internal static ReplayState ConfirmInitial(ReplayState state, long timestamp, CellKind? visualCurrentPiece)
    {
        if (state.Phase == GameEpochPhase.OutsideGame) return state;
        if (state.InitialVisualAt != long.MinValue) return state;
        if (state.NextAt == long.MinValue && visualCurrentPiece is null) return state;
        var supported = new List<Hypothesis>();
        foreach (var item in state.Hypotheses)
        {
            var initial = visualCurrentPiece is { } currentPiece
                ? item with { Current = currentPiece }
                : item;
            var valid = true;
            var choices = initial.HoldChoices.Select(choice =>
            {
                var transaction = state.Transactions.FirstOrDefault(value => value.IntentId == choice.IntentId);
                if (transaction is not { IsPreSpawn: true } || choice.Closed ||
                    state.LastHold is not { } hold ||
                    !PieceFlowEventOrdering.IsAfterInput(hold.TimestampTicks, choice.InputAt)) return choice;
                if (!Matches(initial, hold)) valid = false;
                return choice with { Closed = true, Evidence = choice.Evidence | HoldTransactionEvidence.InitialVisualState,
                    ProvenAt = timestamp };
            }).ToArray();
            if (!valid) continue;
            var holdWasUsed = choices.Any(choice => choice.Kind != HoldTransitionKind.Ignored) ||
                initial.TurnHoldAction is ConfirmedHoldAction.StoreCurrentAndTakeNext or ConfirmedHoldAction.SwapKnownPiece;
            var knownTurn = initial.Current is not null && !initial.HoldUnknown && initial.Queue.Length > 0;
            // A first stable board may be a mid-game connection. Only fresh
            // empty HOLD at a new-game boundary can establish initial use;
            // an occupied image says nothing about use in this turn.
            var freshInitialEmpty = state.EpochReason is GameEpochReason.GameStart or GameEpochReason.Retry &&
                state.LastHold is { State: HoldVisualState.Empty } initialHold &&
                initialHold.TimestampTicks > state.EpochStartedAt && state.NextAt > state.EpochStartedAt;
            var availabilityKnown = initial.HoldAvailabilityKnown || holdWasUsed || freshInitialEmpty;
            supported.Add(initial with
            {
                HoldChoices = choices,
                Advances = initial.Advances.Where(token => !token.IsLock || !token.Confirmed || !token.QueueAcknowledged).ToArray(),
                HoldAvailable = availabilityKnown && !holdWasUsed &&
                    (initial.HoldAvailabilityKnown ? initial.HoldAvailable : freshInitialEmpty),
                HoldAvailabilityKnown = availabilityKnown,
                TurnStartKnown = knownTurn,
                TurnHoldAction = holdWasUsed ? initial.TurnHoldAction : knownTurn ? ConfirmedHoldAction.None : null,
            });
        }
        if (supported.Count == 0) return state with { InformationLost = true, Phase = GameEpochPhase.Recovering };
        return state with { Hypotheses = supported.ToArray(), Phase = GameEpochPhase.Playing, InitialVisualAt = timestamp };
    }

    internal static bool Matches(Hypothesis item, HoldObservation observation) =>
        item.HoldSlot == HoldSlotState.Unknown || (observation.State == HoldVisualState.Empty
            ? item.HoldSlot == HoldSlotState.Empty
            : item.HoldSlot == HoldSlotState.Occupied && (item.Held is null || item.Held == observation.Piece));

    private static bool MatchesBefore(HoldTransactionBefore before, HoldObservation observation) =>
        before.HoldKnowledge == PieceFlowHoldKnowledge.Unknown ||
        (observation.State == HoldVisualState.Empty ? before.HoldKnowledge == PieceFlowHoldKnowledge.Empty
            : before.HoldKnowledge == PieceFlowHoldKnowledge.Piece && before.Held == observation.Piece);

    private static Hypothesis Bind(Hypothesis item, HoldObservation observation) => item with
    {
        Held = observation.Piece,
        HoldSlot = observation.State == HoldVisualState.Empty ? HoldSlotState.Empty : HoldSlotState.Occupied,
    };
}
