using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using static AuthoritativeCommitFixtures;

internal static class AuthoritativeCommitOrderingTests
{
    internal static void FourRapidLocksCommitInGenerationOrder()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out var tracker, out _);
        var predictions = new List<TrackingUpdate>(4);
        var hardDropTicks = new long[] { 100, 350, 600, 850 }; // 4 pieces/s.
        var refreshes = new[]
        {
            new[] { CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T },
            new[] { CellKind.O, CellKind.S, CellKind.Z, CellKind.T, CellKind.I },
            new[] { CellKind.S, CellKind.Z, CellKind.T, CellKind.I, CellKind.J },
        };

        for (var index = 0; index < hardDropTicks.Length; index++)
        {
            var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, hardDropTicks[index]));
            predictions.Add(prediction);
            var pending = AuthoritativeCommitFixtures.Begin(gate, prediction);
            AuthoritativeCommitFixtures.Equal(index + 1L, pending.Generation);
            if (index < refreshes.Length)
            {
                tracker.ApplyNext(AuthoritativeCommitFixtures.Next(refreshes[index], hardDropTicks[index] + 1));
            }
        }

        AuthoritativeCommitFixtures.Equal(4, gate.PendingCount);
        for (var index = 0; index < predictions.Count; index++)
        {
            var result = gate.Observe(
                AuthoritativeCommitFixtures.Observed(predictions[index].Snapshot.Board, hardDropTicks[index] + 2),
                allowRecovery: false);
            AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, result.Outcome);
            AuthoritativeCommitFixtures.True(result.IsCommitted);
            AuthoritativeCommitFixtures.Equal(index + 1L, result.Generation);
            AuthoritativeCommitFixtures.Same(predictions[index].Snapshot.Board, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
            AuthoritativeCommitFixtures.Equal(predictions.Count - index - 1, gate.PendingCount);
        }
    }

    internal static void LegalLineageCommitsOldestOfMultiplePendingLocks()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out var tracker, out _);
        var first = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        AuthoritativeCommitFixtures.Begin(gate, first);
        tracker.ApplyNext(AuthoritativeCommitFixtures.Next([CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T], 101));
        var second = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 350));
        AuthoritativeCommitFixtures.Begin(gate, second);

        var visualOne = AuthoritativeCommitFixtures.HorizontalI(6);
        var firstCommit = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualOne,
                351,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(firstCommit.IsCommitted);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, firstCommit.Outcome);
        AuthoritativeCommitFixtures.Equal(1L, firstCommit.Generation);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(2L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(visualOne, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));

        var visualTwo = AuthoritativeCommitFixtures.AddO(visualOne, 0);
        var secondCommit = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualTwo,
                352,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(secondCommit.IsCommitted);
        AuthoritativeCommitFixtures.Equal(2L, secondCommit.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(3L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(visualTwo, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

    internal static void MultiPlacementSpanConsumesAllPendingLocks()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)));
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 200)));
        var final = AuthoritativeCommitFixtures.AddO(AuthoritativeCommitFixtures.HorizontalI(6), 0);

        var result = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                final,
                201,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(result.IsCommitted);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        AuthoritativeCommitFixtures.Equal(2L, result.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(3L, gate.CommittedVisualRevision);
        AuthoritativeCommitFixtures.Same(final, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }
    internal static void MultiPlacementSpanLeavesFuturePendingLock()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)));
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 300)));
        var spanBoard = AuthoritativeCommitFixtures.AddO(AuthoritativeCommitFixtures.HorizontalI(6), 0);

        var span = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                spanBoard,
                200,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(span.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1L, span.Generation);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);

        var successor = AuthoritativeCommitFixtures.AddO(spanBoard, 3);
        var later = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                successor,
                301,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 4,
                parentBoardRevision: 3,
                boardRevision: 4),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(later.IsCommitted);
        AuthoritativeCommitFixtures.Equal(2L, later.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Same(successor, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }
    internal static void VisualTransitionsCommitBeforeLateInputCallbacks()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        var visualOne = AuthoritativeCommitFixtures.HorizontalI(6);
        var visualTwo = AuthoritativeCommitFixtures.AddO(visualOne, 0);

        var earlyOne = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualOne,
                101,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        var earlyTwo = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualTwo,
                351,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);

        AuthoritativeCommitFixtures.True(earlyOne.IsCommitted);
        AuthoritativeCommitFixtures.True(earlyTwo.IsCommitted);
        AuthoritativeCommitFixtures.Equal(0L, earlyOne.Generation);
        AuthoritativeCommitFixtures.Equal(0L, earlyTwo.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.BufferedObservationCount);
        AuthoritativeCommitFixtures.Same(visualTwo, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));

        AuthoritativeCommitFixtures.True(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)) is null);
        AuthoritativeCommitFixtures.True(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 350)) is null);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
    }

    internal static void NaturalVisualLockDoesNotStealLaterHardDrop()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        var visualTicks = Stopwatch.Frequency;
        var visual = AuthoritativeCommitFixtures.HorizontalI(6);
        var committed = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visual,
                visualTicks,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(committed.IsCommitted);

        var laterInputTicks = visualTicks + (Stopwatch.Frequency / 4);
        var pending = AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, laterInputTicks)));
        AuthoritativeCommitFixtures.Equal(1L, pending.Generation);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);
    }

    internal static void MissingParentWaitsAndThenDrainsInOrder()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)));
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 350)));
        var visualOne = AuthoritativeCommitFixtures.HorizontalI(6);
        var visualTwo = AuthoritativeCommitFixtures.AddO(visualOne, 0);

        var future = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualTwo,
                351,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.BufferedForOrdering, future.Outcome);
        AuthoritativeCommitFixtures.False(future.IsCommitted);
        AuthoritativeCommitFixtures.Equal(2, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(1, gate.BufferedObservationCount);

        var parent = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualOne,
                352,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(parent.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1L, parent.Generation);

        var drained = AuthoritativeCommitFixtures.NotNull(gate.TryCommitBuffered());
        AuthoritativeCommitFixtures.True(drained.IsCommitted);
        AuthoritativeCommitFixtures.Equal(2L, drained.Generation);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(0, gate.BufferedObservationCount);
        AuthoritativeCommitFixtures.Same(visualTwo, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

    internal static void MissingParentHasFiniteObservationBudget()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        for (var index = 0; index < 4; index++)
        {
            AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100 + index * 100)));
        }

        var visualThree = AuthoritativeCommitFixtures.AddO(AuthoritativeCommitFixtures.HorizontalI(6), 0);
        var visualFour = AuthoritativeCommitFixtures.AddO(visualThree, 2);
        var visualFive = AuthoritativeCommitFixtures.AddO(visualFour, 4);
        var visualSix = AuthoritativeCommitFixtures.AddO(visualFive, 0, 2);
        var gapBoards = new[] { visualThree, visualFour, visualFive, visualSix };

        for (var index = 0; index < gapBoards.Length - 1; index++)
        {
            var revision = index + 3;
            var waiting = gate.Observe(
                AuthoritativeCommitFixtures.Observed(
                    gapBoards[index],
                    500 + index,
                    evidence: BoardEvidenceKind.LegalPlacement,
                    queueEpoch: revision,
                    parentBoardRevision: revision - 1,
                    boardRevision: revision),
                allowRecovery: false);
            AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.BufferedForOrdering, waiting.Outcome);
            AuthoritativeCommitFixtures.False(waiting.IsCommitted);
            AuthoritativeCommitFixtures.False(gate.RequiresHistoryRecovery);
        }

        var historyLost = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualSix,
                503,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 6,
                parentBoardRevision: 5,
                boardRevision: 6),
            allowRecovery: false);

        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.HistoryLost, historyLost.Outcome);
        AuthoritativeCommitFixtures.False(historyLost.IsCommitted);
        AuthoritativeCommitFixtures.True(historyLost.PlacementTransition is null);
        AuthoritativeCommitFixtures.True(gate.RequiresHistoryRecovery);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);
        AuthoritativeCommitFixtures.Equal(0, gate.BufferedObservationCount);
        AuthoritativeCommitFixtures.True(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 600)) is null);

        var latched = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                AuthoritativeCommitFixtures.HorizontalI(6),
                601,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.HistoryLost, latched.Outcome);
        AuthoritativeCommitFixtures.True(latched.PlacementTransition is null);

        gate.Reset();
        AuthoritativeCommitFixtures.False(gate.RequiresHistoryRecovery);
        var reseeded = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualSix,
                602,
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 6,
                parentBoardRevision: 0,
                boardRevision: 6,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, reseeded.Outcome);
        AuthoritativeCommitFixtures.True(reseeded.IsCommitted);
        AuthoritativeCommitFixtures.True(reseeded.PlacementTransition is null);
    }

    internal static void StaleVisualTransitionCannotConsumePendingLock()
    {
        var gate = AuthoritativeCommitFixtures.SeedGate(out _, out _);
        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100)));
        var visualOne = AuthoritativeCommitFixtures.HorizontalI(6);
        var first = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                visualOne,
                101,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        AuthoritativeCommitFixtures.True(first.IsCommitted);

        AuthoritativeCommitFixtures.NotNull(gate.BeginLock(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 200)));
        var staleBoard = AuthoritativeCommitFixtures.AddO(visualOne, 0);
        var stale = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                staleBoard,
                201,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.RejectedOutOfOrder, stale.Outcome);
        AuthoritativeCommitFixtures.False(stale.IsCommitted);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);
        AuthoritativeCommitFixtures.Same(visualOne, AuthoritativeCommitFixtures.NotNull(gate.CommittedBoard));
    }

}
