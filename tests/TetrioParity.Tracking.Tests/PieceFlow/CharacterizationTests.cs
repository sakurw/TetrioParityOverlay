using TetrioParity.Core.Domain;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using static PieceFlowFixture;

internal static class PieceFlowCharacterizationTests
{
    internal static void RunAll()
    {
        LegacyInputOnlyHoldIsExplicitlyCharacterized();
        ReorderedCallbacksHaveTheSameObservedFlow();
        RejectionDiagnosticsDoNotChangeFacts();
        ResetDoesNotInventCurrent();
        Console.WriteLine("PASS piece-flow characterization: intent-only baseline, callback order, rejection diagnostics and reset");
    }

    private static void LegacyInputOnlyHoldIsExplicitlyCharacterized()
    {
        // Phase 1 records the defect, not the desired contract. Phase 5 replaces
        // this expectation with the evidence-backed pending/acceptance contract.
        var history = CurrentT();
        history.ObserveInput(Key(GameAction.Hold, 40));
        Require(history.Snapshot.Current == CellKind.I && history.Snapshot.Held == CellKind.T,
            "Legacy eager HOLD behavior changed before the transaction migration.");
        Require(history.Diagnostics.InputEvents == 1, "Input diagnostic missing.");
    }

    private static void ReorderedCallbacksHaveTheSameObservedFlow()
    {
        var forward = CurrentT();
        forward.ObserveInput(Key(GameAction.HardDrop, 40));
        forward.ObserveNext(PieceFlowFixture.Next("LJSOZ", 50));
        var reversed = CurrentT();
        reversed.ObserveNext(PieceFlowFixture.Next("LJSOZ", 50));
        reversed.ObserveInput(Key(GameAction.HardDrop, 40));
        Require(forward.Snapshot.Current == reversed.Snapshot.Current &&
            forward.Snapshot.Next.SequenceEqual(reversed.Snapshot.Next), "Event-time replay depends on callback order.");
        Require(reversed.Diagnostics.ReplayPasses == 1 && reversed.Diagnostics.ReplayedEvents == 4,
            "Late callback replay was not counted.");
    }

    private static void RejectionDiagnosticsDoNotChangeFacts()
    {
        var history = CurrentT();
        Require(!history.ObserveNext(PieceFlowFixture.Next("ZOTIL", 31, session: 99)), "Foreign session accepted.");
        Require(!history.ObserveInput(Key(GameAction.Hold, 0)), "Pre-reset input accepted.");
        Require(!history.ObserveNext(PieceFlowFixture.Next("ILJSO", 30)), "Duplicate image accepted.");
        Require(history.Diagnostics.ForeignRejections == 1 && history.Diagnostics.StaleRejections == 1 &&
            history.Diagnostics.DuplicateRejections == 1, "Rejection diagnostics are incomplete.");
        Require(history.Snapshot.Current == CellKind.T && history.Snapshot.Next.SequenceEqual(PieceFlowFixture.Next("ILJSO", 1).Pieces),
            "Rejected evidence mutated authoritative facts.");
    }

    private static void ResetDoesNotInventCurrent()
    {
        var history = CurrentT();
        history.Reset(100, knownEmptyHold: false, sessionId: 2);
        Require(history.Snapshot.Current is null && history.Snapshot.HoldUnknown &&
            history.Snapshot.Next.Count == 0, "New session inherited old flow.");
        Require(history.Diagnostics.InputEvents == 0 && history.Diagnostics.NextObservations == 0,
            "Per-session counters leaked across reset.");
    }
}
