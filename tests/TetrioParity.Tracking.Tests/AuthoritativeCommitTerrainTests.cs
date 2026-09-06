using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using static AuthoritativeCommitFixtures;

internal static class AuthoritativeCommitTerrainTests
{
    internal static void HardDropKeepsLastCommittedBoardUntilPixelsCatchUp()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out var tracker, out var initial);
        var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        var pending = AuthoritativeCommitFixtures.Begin(gate, prediction);
        AuthoritativeCommitFixtures.Equal(1L, pending.Generation);

        var stale = gate.Observe(AuthoritativeCommitFixtures.Observed(initial, 99), allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.RejectedOutOfOrder, stale.Outcome);
        AuthoritativeCommitFixtures.False(stale.IsCommitted);
        AuthoritativeCommitFixtures.Same(initial, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));

        var mixed = gate.Observe(AuthoritativeCommitFixtures.Observed(initial, 101), allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AwaitingPostLockPixels, mixed.Outcome);
        AuthoritativeCommitFixtures.False(mixed.IsCommitted);
        AuthoritativeCommitFixtures.Same(initial, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));

        var complete = gate.Observe(AuthoritativeCommitFixtures.Observed(prediction.Snapshot.Board, 102), allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, complete.Outcome);
        AuthoritativeCommitFixtures.True(complete.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1L, complete.Generation);
        AuthoritativeCommitFixtures.Same(prediction.Snapshot.Board, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
    }

    internal static void BoardEvidenceBeforeHardDropCallbackIsBuffered()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out var tracker, out var initial);
        var visual = new BoardSnapshot();
        for (var x = 6; x <= 9; x++)
        {
            visual = visual.WithCell(x, 0, CellKind.I);
        }

        var early = gate.Observe(
            AuthoritativeCommitFixtures.Observed(visual, 101, evidence: BoardEvidenceKind.LegalPlacement),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.BufferedForOrdering, early.Outcome);
        AuthoritativeCommitFixtures.False(early.IsCommitted);
        AuthoritativeCommitFixtures.Same(initial, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));

        var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        AuthoritativeCommitFixtures.Begin(gate, prediction);
        var committed = AuthoritativeCommitFixtures.NotNull(gate.TryCommitBuffered());

        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, committed.Outcome);
        AuthoritativeCommitFixtures.True(committed.IsCommitted);
        AuthoritativeCommitFixtures.Same(visual, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

    internal static void GarbageRiseCommitsWithoutPendingLock()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        var garbage = AuthoritativeCommitFixtures.GarbageRow(holeColumn: 4);

        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                garbage,
                20,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        AuthoritativeCommitFixtures.Equal(0L, result.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(2L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(garbage, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
        AuthoritativeCommitFixtures.SequenceEqual(Array.Empty<int>(), result.ClearedRowsBeforeCollapse);
    }

    internal static void GarbageRiseCommitsWithoutConsumingPendingLock()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        var pending = AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)));
        var garbage = AuthoritativeCommitFixtures.GarbageRow(holeColumn: 5);

        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                garbage,
                101,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        AuthoritativeCommitFixtures.Equal(0L, result.Generation);
        AuthoritativeCommitFixtures.Equal(1L, pending.Generation);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(2L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(garbage, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

    internal static void StaleAndInvalidGarbageRiseCannotAdvanceLineage()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        var garbage = AuthoritativeCommitFixtures.GarbageRow(holeColumn: 4);
        var valid = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                garbage,
                100,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(valid.IsCommitted);
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 200)));

        var changed = AuthoritativeCommitFixtures.AddO(garbage, 0, startY: 1);
        var stale = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                changed,
                201,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.RejectedOutOfOrder, stale.Outcome);
        AuthoritativeCommitFixtures.False(stale.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(2L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(garbage, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));

        var invalidSpan = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                changed,
                202,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 2,
                boardRevision: 4,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.RejectedUncorroborated, invalidSpan.Outcome);
        AuthoritativeCommitFixtures.False(invalidSpan.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);

        var invalidPlacementCount = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                changed,
                203,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 2,
                boardRevision: 3,
                placementCount: 1),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.RejectedUncorroborated, invalidPlacementCount.Outcome);
        AuthoritativeCommitFixtures.False(invalidPlacementCount.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(2L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(garbage, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

    internal static void LegalPlacementAfterGarbageRiseConsumesPendingLock()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        var pending = AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)));
        var garbage = AuthoritativeCommitFixtures.GarbageRow(holeColumn: 4);
        var rise = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                garbage,
                101,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(rise.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);

        var placed = AuthoritativeCommitFixtures.AddO(garbage, 0, startY: 1);
        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                placed,
                102,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 2,
                boardRevision: 3,
                placementCount: 1),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        AuthoritativeCommitFixtures.Equal(pending.Generation, result.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(3L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(placed, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

    internal static void LegalVisualEvidenceCanCorrectWrongInputPrediction()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out var tracker, out _);
        var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.MoveLeft, 90));
        prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        AuthoritativeCommitFixtures.Begin(gate, prediction);

        // Simulates an ARR/gravity mismatch: input prediction says column 2,
        // while vision proves a unique legal I placement on the right.
        var visual = new BoardSnapshot();
        for (var x = 6; x <= 9; x++)
        {
            visual = visual.WithCell(x, 0, CellKind.I);
        }

        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(visual, 101, evidence: BoardEvidenceKind.LegalPlacement),
            allowRecovery: true);

        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.Same(visual, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
    }

    internal static void LineClearCommitsBoardAndRowsAtomically()
    {
        var almostFull = BoardSnapshot.FromBottomRows("###....###");
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(AuthoritativeCommitFixtures.Observed(almostFull, 10), allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = AuthoritativeCommitFixtures.Synchronized(CellKind.I);
        tracker.SeedBoard(almostFull, 11);
        var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        AuthoritativeCommitFixtures.Equal(TrackingEventKind.LinesCleared, prediction.Kind);
        AuthoritativeCommitFixtures.Begin(gate, prediction);

        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                prediction.Snapshot.Board,
                101,
                clearedRows: [0],
                evidence: BoardEvidenceKind.LegalPlacement),
            allowRecovery: false);

        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, result.Outcome);
        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.SequenceEqual(new[] { 0 }, result.ClearedRowsBeforeCollapse);
        AuthoritativeCommitFixtures.True(result.PlacementTransition is null);
        AuthoritativeCommitFixtures.Same(prediction.Snapshot.Board, AuthoritativeCommitFixtures.NotNull(result.Board));
        AuthoritativeCommitFixtures.Equal(0, AuthoritativeCommitFixtures.OccupiedCount(AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard)));
    }

    internal static void LegalVisualLineClearOverridesConflictingPrediction()
    {
        var almostFull = BoardSnapshot.FromBottomRows("###....###");
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                almostFull,
                10,
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = AuthoritativeCommitFixtures.Synchronized(CellKind.I);
        tracker.SeedBoard(almostFull, 11);
        var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        AuthoritativeCommitFixtures.Begin(gate, prediction);

        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                prediction.Snapshot.Board,
                101,
                clearedRows: [1],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, result.Outcome);
        AuthoritativeCommitFixtures.SequenceEqual(new[] { 1 }, result.ClearedRowsBeforeCollapse);
        AuthoritativeCommitFixtures.True(result.PlacementTransition is null);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
    }

}
