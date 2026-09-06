using TetrioParity.Core.Domain;
using TetrioParity.Tracking;

internal static class SingleAuthorityTests
{
    internal static void RunAll()
    {
        var history = PieceFlowFixture.CurrentT();
        var tracker = new DeterministicBoardTracker();
        tracker.SeedBoard(new BoardSnapshot(), 40);
        tracker.ApplyConfirmedPieceFlow(history.Snapshot);
        var prediction = tracker.Snapshot;
        PieceFlowFixture.Require(prediction.CurrentPieceKind == CellKind.T && prediction.ActivePiece is null &&
            prediction.NextQueue.SequenceEqual(history.Snapshot.Next),
            "Canonical flow was not imported, or a kind invented an active pose.");
        tracker.ApplyConfirmedPieceFlow(new CausalPieceFlowHistory().Snapshot);
        PieceFlowFixture.Require(tracker.Snapshot.CurrentPieceKind is null && tracker.Snapshot.HoldContainsUnknownPiece,
            "Unknown canonical flow retained a stale deterministic prediction.");
        var next = history.Snapshot.Next;
        var preventedMutation = false;
        try { ((IList<CellKind>)next)[0] = CellKind.Z; }
        catch (NotSupportedException) { preventedMutation = true; }
        PieceFlowFixture.Require(preventedMutation && history.Snapshot.Next[0] == CellKind.I,
            "A consumer mutated the public consensus queue.");
        Console.WriteLine("PASS single piece-flow authority supplies disposable prediction without inventing pose");
    }
}
