using TetrioParity.Core.Domain;
using static TetrioParity.Tracking.PieceFlow.PieceFlowHypothesisReducer;

namespace TetrioParity.Tracking.PieceFlow;

/// <summary>Acknowledges inferred advances before considering any new promotion.</summary>
internal static class PieceFlowLockReducer
{
    internal static ReplayState Apply(ReplayState state, Entry entry)
    {
        var observation = entry.Lock!;
        if (observation.BoardRevision <= state.LastAuthoritativeLockRevision) return state;
        var supported = state.Hypotheses.ToList();
        for (var index = 0; index < observation.PlacementCount; index++)
        {
            var lockedPiece = index == observation.PlacementCount - 1 ? observation.LockedPiece : null;
            supported = supported.Select(item => Reconcile(item, observation, lockedPiece, entry.Sequence + index))
                .OfType<Hypothesis>().ToList();
        }
        var lost = supported.Count == 0;
        if (lost)
        {
            supported.AddRange(state.Hypotheses.Select(item => item with
            {
                Current = null, Queue = [], Advances = [], HoldChoices = [],
                HoldAvailable = true, HoldAvailabilityKnown = true,
                TurnStartKnown = false, TurnHoldAction = null,
                LastLockAt = observation.TimestampTicks, LastLockHoldAction = null,
                LastAuthoritativeLockHoldAction = null,
                TurnId = item.TurnId + observation.PlacementCount,
            }));
        }
        return state with
        {
            Hypotheses = supported.ToArray(), LastAuthoritativeLockRevision = observation.BoardRevision,
            LastAuthoritativeLockAt = observation.TimestampTicks,
            Phase = lost ? GameEpochPhase.Recovering : GameEpochPhase.Playing,
            InformationLost = state.InformationLost || lost,
        };
    }

    private static Hypothesis? Reconcile(Hypothesis item, PieceFlowLockObservation observation,
        CellKind? lockedPiece, long tokenId)
    {
        var confirmed = item.Advances.Select((token, index) => (token, index))
            .Where(pair => pair.token.IsLock && pair.token.Confirmed && !pair.token.Authoritative &&
                pair.token.ObservedAt <= observation.TimestampTicks).ToArray();
        if (confirmed.Length > 0)
        {
            // A known locked kind is stronger than a bootstrap token whose
            // predecessor was unknown. Never acknowledge a different known kind.
            var exact = lockedPiece is null ? confirmed : confirmed.Where(pair => pair.token.LockedPiece == lockedPiece).ToArray();
            var candidates = exact.Length > 0 ? exact : confirmed.Where(pair => pair.token.LockedPiece is null).ToArray();
            if (candidates.Length == 0) return null;
            var (token, selected) = candidates[0];
            return item with
            {
                Advances = item.Advances[(selected + 1)..],
                HoldChoices = CloseChoicesThrough(item.HoldChoices, token.TurnId,
                    HoldTransactionEvidence.AuthoritativeLock, observation.TimestampTicks),
                LastLockAt = Math.Max(item.LastLockAt, observation.TimestampTicks),
                LastLockHoldAction = token.HoldAction,
                LastAuthoritativeLockHoldAction = token.HoldAction,
            };
        }

        var pending = item.Advances.Select((token, index) => (token, index))
            .FirstOrDefault(pair => pair.token.IsLock && !pair.token.Confirmed &&
                pair.token.InputAt < observation.TimestampTicks);
        if (pending.token is { } expected)
        {
            if (lockedPiece is not null && expected.LockedPiece is not null && expected.LockedPiece != lockedPiece) return null;
            var tokens = (AdvanceToken[])item.Advances.Clone();
            tokens[pending.index] = expected with { Confirmed = true, Authoritative = true,
                ObservedAt = observation.TimestampTicks, LockedPiece = lockedPiece ?? expected.LockedPiece };
            return item with
            {
                Advances = tokens.Select(token => !token.IsLock && token.InputAt < observation.TimestampTicks
                    ? token with { Confirmed = true, ObservedAt = observation.TimestampTicks } : token).ToArray(),
                HoldChoices = CloseChoicesThrough(item.HoldChoices, expected.TurnId,
                    HoldTransactionEvidence.AuthoritativeLock, observation.TimestampTicks),
                LastLockAt = observation.TimestampTicks, LastLockHoldAction = expected.HoldAction,
                LastAuthoritativeLockHoldAction = expected.HoldAction,
            };
        }

        if (lockedPiece is not null && item.Current is not null && item.Current != lockedPiece) return null;
        var before = item with { Current = item.Current ?? lockedPiece };
        var advanced = Advance(before, tokenId, long.MinValue, observation.TimestampTicks,
            isLock: true, confirmed: true, queueAcknowledged: false, authoritative: true);
        return advanced with
        {
            Advances = advanced.Advances.Select(token => !token.IsLock && token.InputAt < observation.TimestampTicks
                ? token with { Confirmed = true, ObservedAt = observation.TimestampTicks } : token).ToArray(),
            HoldChoices = CloseChoicesThrough(advanced.HoldChoices, before.TurnId,
                HoldTransactionEvidence.AuthoritativeLock, observation.TimestampTicks),
            LastAuthoritativeLockHoldAction = advanced.LastLockHoldAction,
        };
    }
}
