using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using TetrioParity.Tracking.PieceFlow;
using static PieceFlowFixture;

internal static class HoldTransactionTests
{
    private static NextObservation Next(string pieces, long ticks) => PieceFlowFixture.Next(pieces, ticks);
    internal static void RunAll()
    {
        var tests = new Action[] { EmptyHold, OccupiedHold, BeforeGameIgnored, CountdownIgnored,
            InitialHoldAccepted, InitialHoldAcrossCaptureOverlapRecoversCurrent, FirstImageAfterHold, SameKindSwap, AutoRepeat, MultipleDown,
            SecondHoldBeforeLock, LateHoldCallback, HoldBeforeNextCallback, StaleFrame,
            ForeignFrame, RetryBoundary, LayoutBoundary, CaptureTieAndOverlap,
            NaturalLockAndLateAuthority, CollapseIsConservative, ExplicitRecoveryPolicy, InitialAvailabilityNeedsEvidence };
        var failures = new List<string>();
        foreach (var test in tests)
        {
            try { test(); Console.WriteLine($"PASS HOLD transaction {test.Method.Name}"); }
            catch (Exception error) { failures.Add($"{test.Method.Name}: {error.Message}"); }
        }
        Require(failures.Count == 0, string.Join(Environment.NewLine, failures));
    }

    private static CausalPieceFlowHistory Stable(CellKind? held = null)
    {
        var value = new CausalPieceFlowHistory();
        value.BeginEpoch(GameEpochReason.GameStart, 0, 1, 1);
        value.ObserveHold(Hold(held, 10));
        value.ObserveNext(Next("TILJS", 10) with { LayoutRevision = 1 });
        value.ObserveNext(Next("ILJSO", 30) with { LayoutRevision = 1 });
        value.ConfirmInitialVisualState(31, 1, 1);
        Require(value.Snapshot.Current == CellKind.T && value.Snapshot.HoldAvailabilityKnown, "Invalid stable fixture.");
        return value;
    }
    private static HoldObservation Hold(CellKind? piece, long time, long completed = 0,
        long session = 1, long layout = 1) => new(piece is null ? HoldVisualState.Empty : HoldVisualState.Piece,
            piece, 1, time, "fixture", layout, session, completed);
    private static void Press(CausalPieceFlowHistory value, long time, long id = 1) =>
        value.ObserveInput(new(GameAction.Hold, KeyTransition.Down, time, id));
    private static void Lock(CausalPieceFlowHistory value, long time, CellKind? kind, long revision = 1) =>
        value.ObserveLock(new(time, 1, 1, revision, kind));

    private static void EmptyHold()
    {
        var value = Stable(); Press(value, 40);
        Require(value.Snapshot.Current is null && value.Snapshot.UnresolvedHoldTransactions.Count == 1, "Input became fact.");
        value.ObserveHold(Hold(CellKind.T, 50));
        value.ObserveNext(Next("LJSOZ", 50));
        Require(value.Snapshot.Current == CellKind.I && value.Snapshot.Held == CellKind.T &&
            !value.Snapshot.HoldAvailable && value.Snapshot.HoldAvailabilityKnown &&
            value.Snapshot.RecentHoldTransactions.Single().Status == HoldTransactionStatus.Accepted, "Empty HOLD not proven.");
    }
    private static void OccupiedHold()
    {
        var value = Stable(CellKind.O); Press(value, 40);
        value.ObserveHold(Hold(CellKind.T, 50));
        Require(value.Snapshot.Current == CellKind.O && value.Snapshot.Held == CellKind.T &&
            value.Snapshot.Next.SequenceEqual(Next("ILJSO", 1).Pieces), "Swap consumed NEXT or was not proven.");
        Lock(value, 60, CellKind.O);
        Require(value.Snapshot.LastLockHoldAction == ConfirmedHoldAction.SwapKnownPiece, "Swap lineage missing.");
    }
    private static void BeforeGameIgnored() => IgnoredAtStart(GameEpochReason.InitialConnection);
    private static void CountdownIgnored() => IgnoredAtStart(GameEpochReason.GameStart);
    private static void IgnoredAtStart(GameEpochReason reason)
    {
        var value = new CausalPieceFlowHistory(); value.BeginEpoch(reason, 0, 1, 1, true);
        Press(value, 5); value.ObserveHold(Hold(null, 10)); value.ObserveNext(Next("TILJS", 10));
        Require(value.Snapshot.UnresolvedHoldTransactions.Count == 1, "Unchanged image used as timeout.");
        value.ConfirmInitialVisualState(11, 1, 1);
        Require(value.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty && value.Snapshot.Current is null &&
            value.Snapshot.RecentHoldTransactions.Single().Status == HoldTransactionStatus.Rejected &&
            value.Snapshot.HoldAvailabilityKnown == (reason == GameEpochReason.GameStart),
            "Ignored pre-spawn input survived initial state or a connection invented availability.");
    }
    private static void InitialHoldAccepted()
    {
        var value = new CausalPieceFlowHistory(); value.BeginEpoch(GameEpochReason.GameStart, 0, 1, 1, true);
        value.ObserveNext(Next("ILJSO", 5)); Press(value, 10);
        value.ObserveHold(Hold(CellKind.T, 20)); value.ObserveNext(Next("LJSOZ", 20));
        value.ConfirmInitialVisualState(21, 1, 1);
        Require(value.Snapshot.Held == CellKind.T && value.Snapshot.Current == CellKind.I &&
            value.Snapshot.HoldAvailabilityKnown && !value.Snapshot.HoldAvailable &&
            value.Snapshot.RecentHoldTransactions.Single().Status == HoldTransactionStatus.Accepted,
            "IRS evidence not accepted.");
    }
    private static void InitialHoldAcrossCaptureOverlapRecoversCurrent()
    {
        var value = new CausalPieceFlowHistory(); value.BeginEpoch(GameEpochReason.GameStart, 0, 1, 1, true);
        value.ObserveNext(Next("ILJSO", 5) with { CaptureCompletedAtTicks = 15 });
        Press(value, 10);
        Require(value.Snapshot.Current is null,
            "Overlapping pre-HOLD NEXT capture unexpectedly remained authoritative for CURRENT.");
        value.ObserveHold(Hold(CellKind.T, 20));
        value.ObserveNext(Next("LJSOZ", 20));
        value.ConfirmInitialVisualState(21, 1, 1);
        Require(value.Snapshot.Held == CellKind.T && value.Snapshot.Current == CellKind.I &&
            value.Snapshot.RecentHoldTransactions.Single().Status == HoldTransactionStatus.Accepted,
            "Post-HOLD NEXT failed to restore CURRENT from the proven pre-HOLD queue lineage.");
    }
    private static void FirstImageAfterHold()
    {
        var value = new CausalPieceFlowHistory(); value.BeginEpoch(GameEpochReason.GameStart, 0, 1, 1, true);
        Press(value, 5); value.ObserveHold(Hold(CellKind.T, 10)); value.ObserveNext(Next("ILJSO", 10));
        value.ConfirmInitialVisualState(11, 1, 1);
        Require(value.Snapshot.Held == CellKind.T && value.Snapshot.Current is null, "Post-HOLD NEXT head invented CURRENT.");
    }
    private static void SameKindSwap()
    {
        var value = Stable(CellKind.T); Press(value, 40); value.ObserveHold(Hold(CellKind.T, 50));
        Require(value.Snapshot.Current == CellKind.T && value.Snapshot.Held == CellKind.T &&
            !value.Snapshot.HoldAvailabilityKnown && value.Snapshot.UnresolvedHoldTransactions.Count == 1,
            "Same-kind unchanged image fabricated acceptance/rejection.");
        Lock(value, 60, CellKind.T);
        Require(value.Snapshot.HoldAvailable && value.Snapshot.HoldAvailabilityKnown &&
            value.Snapshot.LastLockHoldAction is null && value.Snapshot.UnresolvedHoldTransactions.Count == 0 &&
            value.Snapshot.RecentHoldTransactions.Single().Status == HoldTransactionStatus.Ambiguous,
            "Ambiguous swap either poisoned future availability or fabricated lineage.");
    }
    private static void AutoRepeat()
    {
        var value = Stable(); Press(value, 40);
        Require(!value.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 41, 1, true)), "Repeat was reported as new input.");
        Require(value.Snapshot.RecentHoldTransactions.Count == 1 && value.Diagnostics.RepeatSuppressions == 1, "Auto-repeat duplicated intent.");
    }
    private static void MultipleDown()
    {
        var value = Stable(); Press(value, 40, 0);
        Require(!value.ObserveInput(new(GameAction.Hold, KeyTransition.Down, 41)), "Repeated Down returned accepted.");
        Require(value.Snapshot.RecentHoldTransactions.Count == 1, "Down before Up duplicated intent.");
        value.ObserveInput(new(GameAction.Hold, KeyTransition.Up, 42)); Press(value, 43, 0);
        Require(value.Snapshot.RecentHoldTransactions.Count == 2, "Released key never created a new intent.");
    }
    private static void SecondHoldBeforeLock()
    {
        var value = Stable(CellKind.O); Press(value, 40); value.ObserveHold(Hold(CellKind.T, 50));
        Press(value, 60, 2);
        Require(value.Snapshot.Current == CellKind.O && value.Snapshot.RecentHoldTransactions.Last().Status == HoldTransactionStatus.Rejected,
            "Second accepted HOLD in one turn.");
    }
    private static void LateHoldCallback()
    {
        var forward = Stable(); forward.ObserveHold(Hold(null, 35)); Press(forward, 40);
        var reverse = Stable(); Press(reverse, 40); reverse.ObserveHold(Hold(null, 35));
        Require(forward.Snapshot.Current == reverse.Snapshot.Current && forward.Snapshot.HypothesisCount == reverse.Snapshot.HypothesisCount &&
            reverse.Snapshot.UnresolvedHoldTransactions.Count == 1, "Callback receipt time became evidence.");
    }
    private static void HoldBeforeNextCallback()
    {
        var forward = Stable(); Press(forward, 40); forward.ObserveHold(Hold(CellKind.T, 50)); forward.ObserveNext(Next("LJSOZ", 50));
        var reverse = Stable(); Press(reverse, 40); reverse.ObserveNext(Next("LJSOZ", 50)); reverse.ObserveHold(Hold(CellKind.T, 50));
        Require(forward.Snapshot.Current == CellKind.I && reverse.Snapshot.Current == CellKind.I &&
            forward.Snapshot.HypothesisCount == reverse.Snapshot.HypothesisCount && reverse.Snapshot.UnresolvedHoldTransactions.Count == 0,
            "Same capture callback order changed transaction.");
    }
    private static void StaleFrame()
    {
        var value = Stable(); value.BeginEpoch(GameEpochReason.Retry, 100, 1, 1);
        Require(!value.ObserveHold(Hold(CellKind.T, 99)) && value.Snapshot.HoldUnknown, "Stale epoch image accepted.");
        var bounded = Stable();
        for (var index = 0; index < 500; index++) bounded.ObserveNext(Next("ILJSO", 40 + index));
        Require(!bounded.ObserveHold(Hold(CellKind.O, 10)) && bounded.Snapshot.HoldKnowledge == PieceFlowHoldKnowledge.Empty,
            "HOLD older than replay checkpoint was accepted.");
    }
    private static void ForeignFrame()
    {
        var value = Stable();
        Require(!value.ObserveHold(Hold(CellKind.O, 40, session: 2)) &&
            !value.ObserveHold(Hold(CellKind.O, 41, layout: 2)) &&
            !value.ObserveHold(Hold(CellKind.O, 42, session: 0)) &&
            !value.ObserveHold(Hold(CellKind.O, 43, layout: 0)) &&
            !value.ObserveLock(new(44, 0, 1, 1, CellKind.T)) && value.Snapshot.Held is null, "Foreign or missing identity accepted.");
    }
    private static void RetryBoundary() => ClearedBoundary(GameEpochReason.Retry);
    private static void LayoutBoundary() => ClearedBoundary(GameEpochReason.LayoutOrPlayerChanged);
    private static void ClearedBoundary(GameEpochReason reason)
    {
        var value = Stable(CellKind.O); Press(value, 40); var epoch = value.Snapshot.GameEpoch;
        value.BeginEpoch(reason, 50, 1, reason == GameEpochReason.Retry ? 1 : 2,
            policy: PieceFlowEpochPolicy.PreserveConfirmedFacts);
        Require(value.Snapshot.GameEpoch == epoch + 1 && value.Snapshot.Current is null && value.Snapshot.HoldUnknown &&
            value.Snapshot.Next.Count == 0 && value.Snapshot.UnresolvedHoldTransactions.Count == 0 &&
            value.Snapshot.EpochPhase == GameEpochPhase.AwaitingInitialVisualState, "New epoch inherited previous turn.");
        Press(value, 60);
        Require(value.Snapshot.RecentHoldTransactions.Count == 0, "Held physical key crossed epoch as new intent.");
    }
    private static void CaptureTieAndOverlap()
    {
        foreach (var start in new[] { 35L, 40L })
        {
            var value = Stable(); Press(value, 40); value.ObserveHold(Hold(null, start, 45));
            Require(value.Snapshot.UnresolvedHoldTransactions.Count == 1 &&
                value.Snapshot.RecentHoldTransactions.Single().Status == HoldTransactionStatus.StillPending,
                "Capture at/before input proved post-input execution.");
        }
    }
    private static void NaturalLockAndLateAuthority()
    {
        var value = Stable(); var last = value.Snapshot.LastLockAtTicks;
        value.ObserveInput(new(GameAction.HardDrop, KeyTransition.Down, 40, 1));
        Require(value.Snapshot.LastLockAtTicks == last && value.Snapshot.HasPendingLockIntent, "HardDrop created lock fact.");
        value.ObserveNext(Next("LJSOZ", 50)); Lock(value, 55, CellKind.T);
        Require(value.Snapshot.Current == CellKind.I && value.Snapshot.Next.SequenceEqual(Next("LJSOZ", 1).Pieces) &&
            value.Snapshot.LastLockHoldAction == ConfirmedHoldAction.None, "Late authority double-promoted or lost known no-HOLD lineage.");
        var natural = Stable(); Lock(natural, 40, CellKind.T); natural.ObserveNext(Next("LJSOZ", 50));
        Require(natural.Snapshot.Current == CellKind.I && natural.Snapshot.HoldAvailable, "Natural lock or NEXT acknowledgement double-consumed.");
    }
    private static void CollapseIsConservative()
    {
        var value = Stable();
        for (var index = 0; index < 12; index++) value.ObserveInput(new(GameAction.HardDrop, KeyTransition.Down, 40 + index, index + 1));
        Require(value.Snapshot.HypothesisCount <= 32 && value.Diagnostics.HypothesisCollapses > 0 &&
            value.Snapshot.Certainty == PieceFlowCertainty.InformationLost && value.Snapshot.Current is null &&
            value.Snapshot.LastLockHoldAction is null, "Hypothesis cap selected arbitrary certainty.");
    }
    private static void ExplicitRecoveryPolicy()
    {
        var value = Stable(CellKind.O); value.BeginEpoch(GameEpochReason.HistoryLost, 50, 1, 1,
            policy: PieceFlowEpochPolicy.PreserveConfirmedFacts);
        Require(value.Snapshot.Current == CellKind.T && value.Snapshot.Held == CellKind.O &&
            !value.Snapshot.HoldAvailabilityKnown && value.Snapshot.LastLockHoldAction is null &&
            value.Snapshot.EpochPhase == GameEpochPhase.Recovering, "Explicit recovery carried turn-local certainty.");
        value.ObserveInput(new(GameAction.HardDrop, KeyTransition.Down, 60, 1));
        value.ObserveNext(Next("LJSOZ", 70));
        Require(value.Snapshot.Current == CellKind.I && !value.Snapshot.HasPendingLockIntent,
            "Preserved NEXT baseline failed to acknowledge the first recovery lock.");
    }

    private static void InitialAvailabilityNeedsEvidence()
    {
        foreach (var reason in new[] { GameEpochReason.InitialConnection, GameEpochReason.LayoutOrPlayerChanged,
            GameEpochReason.HistoryLost, GameEpochReason.GameStart, GameEpochReason.Retry })
        foreach (var piece in new CellKind?[] { null, CellKind.L })
        {
            var value = new CausalPieceFlowHistory();
            value.BeginEpoch(reason, 0, 1, 1);
            value.ObserveNext(Next("TILJS", 10) with { LayoutRevision = 1 });
            value.ObserveHold(Hold(piece, 10));
            value.ConfirmInitialVisualState(11, 1, 1);
            var mayKnow = piece is null && reason is GameEpochReason.GameStart or GameEpochReason.Retry;
            Require(value.Snapshot.Current is null && value.Snapshot.HoldAvailabilityKnown == mayKnow &&
                value.Snapshot.HoldAvailable == mayKnow,
                $"Initial {reason}/{piece} invented availability from a mid-game or occupied HOLD image.");
        }
    }
}
