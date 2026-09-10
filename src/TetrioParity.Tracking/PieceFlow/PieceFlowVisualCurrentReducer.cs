using TetrioParity.Core.Domain;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Exact active-piece pixels constrain CURRENT without proving an input, HOLD, or lock.</summary>
internal static class PieceFlowVisualCurrentReducer
{
    internal static ReplayState Apply(ReplayState state, Entry entry)
    {
        if (state.Phase == GameEpochPhase.OutsideGame || entry.VisualCurrentPiece is not { } observed)
            return state;

        var supported = state.Hypotheses
            .Where(item => item.Current is null || item.Current == observed)
            .Select(item => item.Current == observed ? item : item with { Current = observed })
            .ToArray();
        if (supported.Length > 0)
            return state with
            {
                Hypotheses = supported,
                // When recognition starts after a game is already running, the
                // first authoritative CURRENT image is enough to leave the
                // artificial initial epoch wait. The CURRENT itself is a visual
                // fact; queue and HOLD remain independently unknown until they
                // are proven by their respective reducers.
                Phase = state.Phase == GameEpochPhase.AwaitingInitialVisualState
                    ? GameEpochPhase.Playing
                    : state.Phase,
                InitialVisualAt = state.Phase == GameEpochPhase.AwaitingInitialVisualState
                    ? entry.Timestamp
                    : state.InitialVisualAt,
            };

        // A fresh exact image can recover CURRENT from a model contradiction,
        // but it cannot establish the missed turn boundary or HOLD availability.
        // Keep the direct fact while blocking decision search until other causal
        // evidence restores a coherent turn/queue lineage.
        return state with
        {
            Hypotheses = state.Hypotheses.Select(item => item with
            {
                Current = observed,
                HoldAvailable = false,
                HoldAvailabilityKnown = false,
                TurnStartKnown = false,
                TurnHoldAction = null,
            }).ToArray(),
            InformationLost = true,
            Phase = state.Phase == GameEpochPhase.Playing ? GameEpochPhase.Recovering : state.Phase,
        };
    }
}
