using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

internal static class AuthoritativeBoardCommitGateTests
{
    internal static void RunAll()
    {
        var tests = new Action[]
        {
            HardDropKeepsLastCommittedBoardUntilPixelsCatchUp,
            BoardEvidenceBeforeHardDropCallbackIsBuffered,
            GarbageRiseCommitsWithoutPendingLock,
            GarbageRiseCommitsWithoutConsumingPendingLock,
            StaleAndInvalidGarbageRiseCannotAdvanceLineage,
            LegalPlacementAfterGarbageRiseConsumesPendingLock,
            LegalVisualEvidenceCanCorrectWrongInputPrediction,
            LineClearCommitsBoardAndRowsAtomically,
            LegalVisualLineClearOverridesConflictingPrediction,
            ConfirmedTsdCarriesImmutableEngineReadyEvidence,
            MissingVisualClearRowsSuppressesPlacementEvidence,
            MixedGarbageAndMultiPlacementSuppressPlacementEvidence,
            ConsecutiveTPredictionsRetainGenerationSpecificEvidence,
            CandidateSpecificInputEvidenceIsNotCopiedAcrossVisualAlternatives,
            HighRotateHardDropEvidenceRebasesToReachableVisualEdge,
            HighRotateHardDropTstRemainsConfirmedEndToEnd,
            VisualTssCandidateFlowsThroughUnifiedEngine,
            VisualOnlyLockAcceptsCandidateScopedReplayEvidence,
            ExternalEvidenceRequiresExactFreshContext,
            RejectedCandidateEvidenceReasonsReachAnalyzer,
            UnsupportedGateMovementProfileNeverTrustsEvidence,
            AmbiguousVisualCandidatesArePreservedWithoutFirstSelection,
            UnsafeVisualCandidatesFailClosed,
            FourRapidLocksCommitInGenerationOrder,
            LegalLineageCommitsOldestOfMultiplePendingLocks,
            MultiPlacementSpanConsumesAllPendingLocks,
            MultiPlacementSpanLeavesFuturePendingLock,
            VisualTransitionsCommitBeforeLateInputCallbacks,
            NaturalVisualLockDoesNotStealLaterHardDrop,
            MissingParentWaitsAndThenDrainsInOrder,
            MissingParentHasFiniteObservationBudget,
            StaleVisualTransitionCannotConsumePendingLock,
        };
        var failures = new List<Exception>();
        foreach (var test in tests)
        {
            try
            {
                test();
            }
            catch (Exception exception)
            {
                failures.Add(new InvalidOperationException($"{test.Method.Name}: {exception.Message}"));
            }
        }

        if (failures.Count > 0)
        {
            throw new AggregateException(failures);
        }

        Console.WriteLine("PASS authoritative board commit gate (32 scenarios)");
    }

    private static void HardDropKeepsLastCommittedBoardUntilPixelsCatchUp()
    {
        var gate = SeedGate(out var tracker, out var initial);
        var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        var pending = Begin(gate, prediction);
        Equal(1L, pending.Generation);

        var stale = gate.Observe(Observed(initial, 99), allowRecovery: false);
        Equal(BoardCommitOutcome.RejectedOutOfOrder, stale.Outcome);
        False(stale.IsCommitted);
        Same(initial, NotNull(gate.CommittedBoard));

        var mixed = gate.Observe(Observed(initial, 101), allowRecovery: false);
        Equal(BoardCommitOutcome.AwaitingPostLockPixels, mixed.Outcome);
        False(mixed.IsCommitted);
        Same(initial, NotNull(gate.CommittedBoard));

        var complete = gate.Observe(Observed(prediction.Snapshot.Board, 102), allowRecovery: false);
        Equal(BoardCommitOutcome.ConfirmedPrediction, complete.Outcome);
        True(complete.IsCommitted);
        Equal(1L, complete.Generation);
        Same(prediction.Snapshot.Board, NotNull(gate.CommittedBoard));
        Equal(0, gate.PendingCount);
    }

    private static void BoardEvidenceBeforeHardDropCallbackIsBuffered()
    {
        var gate = SeedGate(out var tracker, out var initial);
        var visual = new BoardSnapshot();
        for (var x = 6; x <= 9; x++)
        {
            visual = visual.WithCell(x, 0, CellKind.I);
        }

        var early = gate.Observe(
            Observed(visual, 101, evidence: BoardEvidenceKind.LegalPlacement),
            allowRecovery: false);
        Equal(BoardCommitOutcome.BufferedForOrdering, early.Outcome);
        False(early.IsCommitted);
        Same(initial, NotNull(gate.CommittedBoard));

        var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        Begin(gate, prediction);
        var committed = NotNull(gate.TryCommitBuffered());

        Equal(BoardCommitOutcome.AcceptedLegalRecovery, committed.Outcome);
        True(committed.IsCommitted);
        Same(visual, NotNull(gate.CommittedBoard));
    }

    private static void GarbageRiseCommitsWithoutPendingLock()
    {
        var gate = SeedGate(out _, out _);
        var garbage = GarbageRow(holeColumn: 4);

        var result = gate.Observe(
            Observed(
                garbage,
                20,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);

        True(result.IsCommitted);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        Equal(0L, result.Generation);
        Equal(0, gate.PendingCount);
        Equal(2L, gate.CommittedVisualRevision);
        Same(garbage, NotNull(gate.CommittedBoard));
        SequenceEqual(Array.Empty<int>(), result.ClearedRowsBeforeCollapse);
    }

    private static void GarbageRiseCommitsWithoutConsumingPendingLock()
    {
        var gate = SeedGate(out _, out _);
        var pending = NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100)));
        var garbage = GarbageRow(holeColumn: 5);

        var result = gate.Observe(
            Observed(
                garbage,
                101,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);

        True(result.IsCommitted);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        Equal(0L, result.Generation);
        Equal(1L, pending.Generation);
        Equal(1, gate.PendingCount);
        Equal(2L, gate.CommittedVisualRevision);
        Same(garbage, NotNull(gate.CommittedBoard));
    }

    private static void StaleAndInvalidGarbageRiseCannotAdvanceLineage()
    {
        var gate = SeedGate(out _, out _);
        var garbage = GarbageRow(holeColumn: 4);
        var valid = gate.Observe(
            Observed(
                garbage,
                100,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);
        True(valid.IsCommitted);
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 200)));

        var changed = AddO(garbage, 0, startY: 1);
        var stale = gate.Observe(
            Observed(
                changed,
                201,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.RejectedOutOfOrder, stale.Outcome);
        False(stale.IsCommitted);
        Equal(1, gate.PendingCount);
        Equal(2L, gate.CommittedVisualRevision);
        Same(garbage, NotNull(gate.CommittedBoard));

        var invalidSpan = gate.Observe(
            Observed(
                changed,
                202,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 2,
                boardRevision: 4,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.RejectedUncorroborated, invalidSpan.Outcome);
        False(invalidSpan.IsCommitted);
        Equal(1, gate.PendingCount);

        var invalidPlacementCount = gate.Observe(
            Observed(
                changed,
                203,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 2,
                boardRevision: 3,
                placementCount: 1),
            allowRecovery: false);
        Equal(BoardCommitOutcome.RejectedUncorroborated, invalidPlacementCount.Outcome);
        False(invalidPlacementCount.IsCommitted);
        Equal(1, gate.PendingCount);
        Equal(2L, gate.CommittedVisualRevision);
        Same(garbage, NotNull(gate.CommittedBoard));
    }

    private static void LegalPlacementAfterGarbageRiseConsumesPendingLock()
    {
        var gate = SeedGate(out _, out _);
        var pending = NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100)));
        var garbage = GarbageRow(holeColumn: 4);
        var rise = gate.Observe(
            Observed(
                garbage,
                101,
                evidence: BoardEvidenceKind.GarbageRise,
                queueEpoch: 1,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCount: 0),
            allowRecovery: false);
        True(rise.IsCommitted);
        Equal(1, gate.PendingCount);

        var placed = AddO(garbage, 0, startY: 1);
        var result = gate.Observe(
            Observed(
                placed,
                102,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 2,
                boardRevision: 3,
                placementCount: 1),
            allowRecovery: false);

        True(result.IsCommitted);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        Equal(pending.Generation, result.Generation);
        Equal(0, gate.PendingCount);
        Equal(3L, gate.CommittedVisualRevision);
        Same(placed, NotNull(gate.CommittedBoard));
    }

    private static void LegalVisualEvidenceCanCorrectWrongInputPrediction()
    {
        var gate = SeedGate(out var tracker, out _);
        var prediction = tracker.ApplyInput(Down(GameAction.MoveLeft, 90));
        prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        Begin(gate, prediction);

        // Simulates an ARR/gravity mismatch: input prediction says column 2,
        // while vision proves a unique legal I placement on the right.
        var visual = new BoardSnapshot();
        for (var x = 6; x <= 9; x++)
        {
            visual = visual.WithCell(x, 0, CellKind.I);
        }

        var result = gate.Observe(
            Observed(visual, 101, evidence: BoardEvidenceKind.LegalPlacement),
            allowRecovery: true);

        Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        True(result.IsCommitted);
        Same(visual, NotNull(gate.CommittedBoard));
        Equal(0, gate.PendingCount);
    }

    private static void LineClearCommitsBoardAndRowsAtomically()
    {
        var almostFull = BoardSnapshot.FromBottomRows("###....###");
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(Observed(almostFull, 10), allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = Synchronized(CellKind.I);
        tracker.SeedBoard(almostFull, 11);
        var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        Equal(TrackingEventKind.LinesCleared, prediction.Kind);
        Begin(gate, prediction);

        var result = gate.Observe(
            Observed(
                prediction.Snapshot.Board,
                101,
                clearedRows: [0],
                evidence: BoardEvidenceKind.LegalPlacement),
            allowRecovery: false);

        Equal(BoardCommitOutcome.ConfirmedPrediction, result.Outcome);
        True(result.IsCommitted);
        SequenceEqual(new[] { 0 }, result.ClearedRowsBeforeCollapse);
        True(result.PlacementTransition is null);
        Same(prediction.Snapshot.Board, NotNull(result.Board));
        Equal(0, OccupiedCount(NotNull(gate.CommittedBoard)));
    }

    private static void LegalVisualLineClearOverridesConflictingPrediction()
    {
        var almostFull = BoardSnapshot.FromBottomRows("###....###");
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            Observed(
                almostFull,
                10,
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = Synchronized(CellKind.I);
        tracker.SeedBoard(almostFull, 11);
        var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        Begin(gate, prediction);

        var result = gate.Observe(
            Observed(
                prediction.Snapshot.Board,
                101,
                clearedRows: [1],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        True(result.IsCommitted);
        Equal(BoardCommitOutcome.ConfirmedPrediction, result.Outcome);
        SequenceEqual(new[] { 1 }, result.ClearedRowsBeforeCollapse);
        True(result.PlacementTransition is null);
        Equal(0, gate.PendingCount);
    }

    private static void ConfirmedTsdCarriesImmutableEngineReadyEvidence()
    {
        var scenario = BeginTsdScenario();
        SequenceEqual(new[] { 4, 5 }, scenario.Pending.ClearedRowsBeforeCollapse);
        False(scenario.Pending.ClearedRowsBeforeCollapse is int[]);
        Throws<NotSupportedException>(() =>
            ((IList<int>)scenario.Pending.ClearedRowsBeforeCollapse)[0] = 30);
        var lastLock = NotNull(scenario.Prediction.Snapshot.LastLock);
        var predictedSpin = NotNull(lastLock.SpinEvidence);
        True(predictedSpin.LastSuccessfulActionWasRotation);
        True(predictedSpin.KickIndex.HasValue);
        var originalCells = (TetrioParity.Tracking.GridPoint[])lastLock.LockedCells;
        var originalClears = (IList<int>)lastLock.ClearedRows;

        // BeginLock must snapshot tracker-owned collections rather than retaining
        // mutable aliases from the prediction snapshot.
        originalCells[0] = new TetrioParity.Tracking.GridPoint(-1, -1);
        originalClears[0] = 30;

        var committed = scenario.Gate.Observe(
            Observed(
                scenario.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        Equal(BoardCommitOutcome.ConfirmedPrediction, committed.Outcome);
        True(committed.IsCommitted);
        Equal<CellKind?>(CellKind.T, committed.LockedPiece);
        False(committed.ClearedRowsBeforeCollapse is int[]);
        Throws<NotSupportedException>(() =>
            ((IList<int>)committed.ClearedRowsBeforeCollapse)[0] = 0);
        var placement = NotNull(committed.PlacementTransition);
        var committedSpin = NotNull(placement.SpinEvidence);
        True(committedSpin.LastSuccessfulActionWasRotation);
        Equal(predictedSpin.FinalRotationQuarterTurns, committedSpin.FinalRotationQuarterTurns);
        Equal(predictedSpin.FinalOrigin, committedSpin.FinalOrigin);
        Equal(predictedSpin.KickIndex, committedSpin.KickIndex);
        Same(scenario.Before, placement.BeforeBoard);
        Same(scenario.Prediction.Snapshot.Board, placement.AfterBoard);
        Equal(CellKind.T, placement.Piece);
        SequenceEqual(new[] { 4, 5 }, placement.ClearedRows);
        SetEqual(
            new[]
            {
                new CoreGridPoint(4, 4),
                new CoreGridPoint(3, 5),
                new CoreGridPoint(4, 5),
                new CoreGridPoint(5, 5),
            },
            placement.PlacedCells);
        Throws<NotSupportedException>(() =>
            ((IList<CoreGridPoint>)placement.PlacedCells)[0] = new CoreGridPoint(0, 0));
        Throws<NotSupportedException>(() =>
            ((IList<int>)placement.ClearedRows)[0] = 0);

        var transition = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(
                placement,
                [new ParityFrame(AxisColumn: 4, ReferenceRow: 4)]));
        Equal(TransitionScopeStatus.ExactAffine, transition.ScopeStatus);
        Equal(2, transition.ActualClearCount);
        Equal(SpinClearDisplayKind.Double, transition.DisplayKind);
        Equal(ProjectedTransitionClass.R0, transition.EventClass);
        Equal(new PtVector(-2, 1), ToRaw(NotNull(transition.SourceParity)));
        Equal(new PtVector(-1, 0), ToRaw(NotNull(transition.CanonicalPostParity)));
    }

    private static void MissingVisualClearRowsSuppressesPlacementEvidence()
    {
        foreach (IReadOnlyList<int>? visualClears in new IReadOnlyList<int>?[]
                 {
                     null,
                     Array.Empty<int>(),
                 })
        {
            var scenario = BeginTsdScenario();
            var committed = scenario.Gate.Observe(
                Observed(
                    scenario.Prediction.Snapshot.Board,
                    101,
                    clearedRows: visualClears,
                    evidence: BoardEvidenceKind.LegalPlacement,
                    queueEpoch: 2,
                    parentBoardRevision: 1,
                    boardRevision: 2),
                allowRecovery: false);

            Equal(BoardCommitOutcome.ConfirmedPrediction, committed.Outcome);
            True(committed.IsCommitted);
            True(committed.PlacementTransition is null);
            SequenceEqual(Array.Empty<int>(), committed.ClearedRowsBeforeCollapse);
        }
    }

    private static void MixedGarbageAndMultiPlacementSuppressPlacementEvidence()
    {
        var mixed = BeginTsdScenario();
        var mixedCommit = mixed.Gate.Observe(
            Observed(
                mixed.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                garbageRowsAdded: 1),
            allowRecovery: false);
        Equal(BoardCommitOutcome.ConfirmedPrediction, mixedCommit.Outcome);
        True(mixedCommit.IsCommitted);
        True(mixedCommit.PlacementTransition is null);
        Equal(1, mixedCommit.PlacementCount);
        Equal(1, mixedCommit.GarbageRowsAdded);
        Equal(1L, mixedCommit.ParentBoardRevision);
        Equal(2L, mixedCommit.BoardRevision);

        var multi = BeginTsdScenario();
        var multiCommit = multi.Gate.Observe(
            Observed(
                multi.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2),
            allowRecovery: false);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, multiCommit.Outcome);
        True(multiCommit.IsCommitted);
        True(multiCommit.PlacementTransition is null);
        Equal(2, multiCommit.PlacementCount);
        Equal(0, multiCommit.GarbageRowsAdded);
        Equal(1L, multiCommit.ParentBoardRevision);
        Equal(3L, multiCommit.BoardRevision);

        var initialGate = new AuthoritativeBoardCommitGate();
        var reseeded = initialGate.Observe(
            Observed(
                mixed.Before,
                200,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, reseeded.Outcome);
        True(reseeded.PlacementTransition is null);
    }

    private static void ConsecutiveTPredictionsRetainGenerationSpecificEvidence()
    {
        var initial = new BoardSnapshot();
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            Observed(
                initial,
                10,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = new DeterministicBoardTracker();
        tracker.ApplyNext(Next(
            [CellKind.T, CellKind.T, CellKind.J, CellKind.L, CellKind.O],
            1));
        tracker.ApplyNext(Next(
            [CellKind.T, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
            2));
        tracker.SeedBoard(initial, 11);

        var firstPrediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        var firstPending = Begin(gate, firstPrediction);
        tracker.ApplyNext(Next(
            [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z],
            101));
        var secondPrediction = tracker.ApplyInput(Down(GameAction.HardDrop, 200));
        var secondPending = Begin(gate, secondPrediction);

        Equal(1L, firstPending.Generation);
        Equal(2L, secondPending.Generation);
        Same(initial, firstPending.BoardBeforeLock);
        Same(firstPrediction.Snapshot.Board, secondPending.BoardBeforeLock);
        Equal(2, gate.PendingCount);

        var firstCommit = gate.Observe(
            Observed(
                firstPrediction.Snapshot.Board,
                201,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        Equal(BoardCommitOutcome.ConfirmedPrediction, firstCommit.Outcome);
        Equal(1L, firstCommit.Generation);
        var firstPlacement = NotNull(firstCommit.PlacementTransition);
        Same(initial, firstPlacement.BeforeBoard);
        Same(firstPrediction.Snapshot.Board, firstPlacement.AfterBoard);
        Equal(CellKind.T, firstPlacement.Piece);
        SetEqual(ToCorePoints(NotNull(firstPrediction.Snapshot.LastLock).LockedCells),
            firstPlacement.PlacedCells);
        SequenceEqual(Array.Empty<int>(), firstPlacement.ClearedRows);
        Equal(1, gate.PendingCount);

        var secondCommit = gate.Observe(
            Observed(
                secondPrediction.Snapshot.Board,
                202,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);
        Equal(BoardCommitOutcome.ConfirmedPrediction, secondCommit.Outcome);
        Equal(2L, secondCommit.Generation);
        var secondPlacement = NotNull(secondCommit.PlacementTransition);
        Same(firstPlacement.AfterBoard, secondPlacement.BeforeBoard);
        Same(secondPrediction.Snapshot.Board, secondPlacement.AfterBoard);
        Equal(CellKind.T, secondPlacement.Piece);
        SetEqual(ToCorePoints(NotNull(secondPrediction.Snapshot.LastLock).LockedCells),
            secondPlacement.PlacedCells);
        SequenceEqual(Array.Empty<int>(), secondPlacement.ClearedRows);
        Equal(0, gate.PendingCount);

        False(firstPlacement.PlacedCells.SequenceEqual(secondPlacement.PlacedCells));
        Same(firstPlacement.AfterBoard, secondPending.BoardBeforeLock);
    }

    private static void VisualTssCandidateFlowsThroughUnifiedEngine()
    {
        var fixture = CreateTssFixture();
        var gate = SeedVisualGate(fixture.Before);
        var placedCells = fixture.PlacedCells.ToList();
        var clearedRows = fixture.ClearedRows.ToList();
        var candidate = new BoardPlacementCandidate(
            fixture.Before,
            fixture.After,
            CellKind.T,
            placedCells,
            clearedRows);
        var sourceCandidates = new List<BoardPlacementCandidate> { candidate };
        var observation = Observed(
            fixture.After,
            20,
            clearedRows: fixture.ClearedRows,
            evidence: BoardEvidenceKind.LegalPlacement,
            queueEpoch: 2,
            parentBoardRevision: 1,
            boardRevision: 2,
            placementCandidates: sourceCandidates);

        // Both public boundaries must own immutable snapshots of their source lists.
        placedCells[0] = new CoreGridPoint(0, 39);
        clearedRows[0] = 39;
        sourceCandidates.Clear();

        var committed = gate.Observe(observation, allowRecovery: false);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, committed.Outcome);
        True(committed.IsCommitted);
        Equal(1, committed.PlacementTransitions.Count);
        var transition = committed.PlacementTransitions.Single();
        True(ReferenceEquals(transition, committed.PlacementTransition));
        Same(fixture.Before, transition.BeforeBoard);
        Same(fixture.After, transition.AfterBoard);
        Equal(CellKind.T, transition.Piece);
        SetEqual(fixture.PlacedCells, transition.PlacedCells);
        SequenceEqual(fixture.ClearedRows, transition.ClearedRows);

        var analysis = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(
                transition,
                [new ParityFrame(fixture.Axis, fixture.ReferenceRow)]));
        Equal(TransitionScopeStatus.ExactAffine, analysis.ScopeStatus);
        Equal(1, analysis.ActualClearCount);
        Equal(SpinClearDisplayKind.Single, analysis.DisplayKind);
        True(analysis.EventClass is not null);
    }

    private static void VisualOnlyLockAcceptsCandidateScopedReplayEvidence()
    {
        CoreGridPoint[] cells =
        [
            new(4, 0), new(5, 0), new(6, 0), new(5, 1),
        ];
        var before = FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            cells);
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        var provider = new ReplayEvidenceProvider();
        var gate = new AuthoritativeBoardCommitGate(
            spinEvidenceProviders: [provider]);
        Equal(BoardCommitOutcome.InitialSeed, gate.Observe(
            Observed(
                before,
                10,
                clearedRows: [],
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false).Outcome);

        var committed = gate.Observe(
            Observed(
                after,
                20,
                clearedRows: simulation.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [
                    new BoardPlacementCandidate(
                        before,
                        after,
                        CellKind.T,
                        cells,
                        simulation.ClearedRows),
                ]),
            allowRecovery: false);

        Equal(1, provider.Calls);
        Equal(20L, committed.VisualTimestampTicks);
        var placement = NotNull(committed.PlacementTransition);
        Equal(SpinEvidenceProvenance.ReplayMetadata,
            NotNull(placement.SpinEvidence).Provenance);
        var recognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed, expectedAxisColumn: 4)
            .SpinRecognition.Candidates.Single();
        Equal(SpinEvidenceSource.ReplayMetadata, recognition.EvidenceSource);
        True(recognition.Status is
            SpinRecognitionStatus.ConfirmedFull or
            SpinRecognitionStatus.ConfirmedMini);
    }

    private static void ExternalEvidenceRequiresExactFreshContext()
    {
        var expectedContext = new SpinEvidenceContext(
            SessionId: 0,
            ParentBoardRevision: 1,
            BoardRevision: 2,
            Generation: 1,
            TimestampTicks: 20);
        Func<SpinEvidenceContext, SpinEvidenceContext>[] mutations =
        [
            static context => context with { SessionId = context.SessionId - 1 },
            static context => context with
            {
                ParentBoardRevision = context.ParentBoardRevision - 1,
            },
            static context => context with { BoardRevision = context.BoardRevision - 1 },
            static context => context with { Generation = context.Generation - 1 },
            static context => context with { TimestampTicks = context.TimestampTicks - 1 },
        ];

        var accepted = CommitVisualTssWithProvider(new ReplayEvidenceProvider());
        NotNull(accepted.PlacementTransition?.SpinEvidence);
        Equal(0, accepted.PlacementTransition!.RejectedSpinEvidence.Count);
        var acceptedRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(accepted, expectedAxisColumn: 4)
            .SpinRecognition;
        True(acceptedRecognition.Consensus is
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini);

        foreach (var mutation in mutations)
        {
            var rejected = CommitVisualTssWithProvider(
                new ReplayEvidenceProvider(contextSelector: mutation));
            var placement = NotNull(rejected.PlacementTransition);
            True(placement.SpinEvidence is null);
            var rejectedEvidence = placement.RejectedSpinEvidence.Single();
            Equal(SpinEvidenceRejectionReason.ContextMismatch,
                rejectedEvidence.Reason);
            Equal<SpinEvidenceContext?>(
                mutation(expectedContext),
                rejectedEvidence.ClaimedContext);
            Equal<SpinEvidenceContext?>(
                expectedContext,
                rejectedEvidence.ExpectedContext);
            Equal(SpinEvidenceProvenance.ReplayMetadata,
                rejectedEvidence.Evidence.Provenance);
            NotNull(rejectedEvidence.Evidence.FinalRotationKick);
            var recognition = new CommittedTerrainTransitionAnalyzer()
                .AnalyzeDetailed(rejected, expectedAxisColumn: 4)
                .SpinRecognition;
            True(recognition.Reasons.Contains(
                SpinRecognitionFailureReason.EvidenceContextMismatch));
            True(recognition.Consensus is not (
                SpinRecognitionConsensus.ConfirmedFull or
                SpinRecognitionConsensus.ConfirmedMini));
        }
    }

    private static void RejectedCandidateEvidenceReasonsReachAnalyzer()
    {
        var wrongPose = CommitVisualTssWithProvider(new ReplayEvidenceProvider(
            evidenceSelector: static evidence => evidence with
            {
                FinalOrigin = new CoreGridPoint(
                    evidence.FinalOrigin!.Value.X + 1,
                    evidence.FinalOrigin.Value.Y),
            }));
        var wrongPosePlacement = NotNull(wrongPose.PlacementTransition);
        True(wrongPosePlacement.SpinEvidence is null);
        var wrongPoseEvidence = wrongPosePlacement.RejectedSpinEvidence.Single();
        Equal(SpinEvidenceRejectionReason.PoseOrKickMismatch,
            wrongPoseEvidence.Reason);
        True(wrongPoseEvidence.ClaimedContext.HasValue);
        Equal(wrongPoseEvidence.ClaimedContext, wrongPoseEvidence.ExpectedContext);
        True(wrongPoseEvidence.Evidence.FinalOrigin !=
            new CoreGridPoint(
                NotNull(wrongPosePlacement.PoseEvidence).OriginX,
                wrongPosePlacement.PoseEvidence!.OriginY));
        var wrongPoseRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(wrongPose, expectedAxisColumn: 4)
            .SpinRecognition;
        True(wrongPoseRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.PoseEvidenceMismatch));

        var wrongProfile = CommitVisualTssWithProvider(new ReplayEvidenceProvider(
            evidenceSelector: static evidence => evidence with
            {
                MovementRuleProfileId = "foreign-profile",
            }));
        var wrongProfilePlacement = NotNull(wrongProfile.PlacementTransition);
        True(wrongProfilePlacement.SpinEvidence is null);
        var wrongProfileEvidence = wrongProfilePlacement.RejectedSpinEvidence.Single();
        Equal(SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            wrongProfileEvidence.Reason);
        True(wrongProfileEvidence.ClaimedContext.HasValue);
        Equal(wrongProfileEvidence.ClaimedContext, wrongProfileEvidence.ExpectedContext);
        Equal("foreign-profile", wrongProfileEvidence.Evidence.MovementRuleProfileId);
        var wrongProfileRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(wrongProfile, expectedAxisColumn: 4)
            .SpinRecognition;
        True(wrongProfileRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));

        var nestedWrongProfile = CommitVisualTssWithProvider(new ReplayEvidenceProvider(
            evidenceSelector: static evidence => evidence with
            {
                FinalRotationKick = evidence.FinalRotationKick! with
                {
                    MovementProfileId = "nested-foreign-profile",
                },
            }));
        var nestedPlacement = NotNull(nestedWrongProfile.PlacementTransition);
        True(nestedPlacement.SpinEvidence is null);
        var nestedRejected = nestedPlacement.RejectedSpinEvidence.Single();
        Equal(SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            nestedRejected.Reason);
        Equal("nested-foreign-profile",
            nestedRejected.Evidence.FinalRotationKick?.MovementProfileId);
        var nestedRecognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(nestedWrongProfile, expectedAxisColumn: 4)
            .SpinRecognition;
        True(nestedRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));
        True(nestedRecognition.Consensus is not (
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini));
    }

    private static void UnsupportedGateMovementProfileNeverTrustsEvidence()
    {
        var kicks = new CountingKickProvider("unsupported:room-profile");
        var movementRules = new TetrioParity.Core.Gameplay.MovementRuleProfile(
            kicks.ProfileId,
            kicks);
        var committed = CommitVisualTssWithProvider(
            new ReplayEvidenceProvider(),
            movementRules);

        Equal(0, kicks.Calls);
        var placement = NotNull(committed.PlacementTransition);
        True(placement.SpinEvidence is null);
        Equal(SpinEvidenceRejectionReason.UnsupportedMovementProfile,
            placement.RejectedSpinEvidence.Single().Reason);

        // Even if a caller accidentally analyzes the transition with the
        // default profile, rejected provider evidence remains diagnostic-only.
        var recognition = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed, expectedAxisColumn: 4)
            .SpinRecognition;
        True(recognition.Reasons.Contains(
            SpinRecognitionFailureReason.UnsupportedMovementProfile));
        True(recognition.Consensus is not (
            SpinRecognitionConsensus.ConfirmedFull or
            SpinRecognitionConsensus.ConfirmedMini));
    }

    private static BoardCommitResult CommitVisualTssWithProvider(
        ReplayEvidenceProvider provider,
        TetrioParity.Core.Gameplay.MovementRuleProfile? movementRules = null)
    {
        CoreGridPoint[] placedCells =
        [
            new(4, 0), new(5, 0), new(6, 0), new(5, 1),
        ];
        var before = FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        var gate = new AuthoritativeBoardCommitGate(
            movementRules,
            spinEvidenceProviders: [provider]);
        Equal(BoardCommitOutcome.InitialSeed, gate.Observe(
            Observed(
                before,
                10,
                clearedRows: [],
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false).Outcome);
        var pending = NotNull(gate.BeginLock(
            Down(GameAction.HardDrop, 11),
            prediction: null));
        Equal(1L, pending.Generation);

        var committed = gate.Observe(
            Observed(
                after,
                20,
                clearedRows: simulation.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [
                    new BoardPlacementCandidate(
                        before,
                        after,
                        CellKind.T,
                        placedCells,
                        simulation.ClearedRows),
                ]),
            allowRecovery: false);
        True(committed.IsCommitted);
        Equal(1L, committed.Generation);
        return committed;
    }

    private static void CandidateSpecificInputEvidenceIsNotCopiedAcrossVisualAlternatives()
    {
        var scenario = BeginTsdScenario();
        var lastLock = NotNull(scenario.Prediction.Snapshot.LastLock);
        var cells = ToCorePoints(lastLock.LockedCells);
        BoardPlacementCandidate[] candidates =
        [
            new(
                scenario.Before,
                scenario.Prediction.Snapshot.Board,
                CellKind.I,
                cells,
                lastLock.ClearedRows),
            new(
                scenario.Before,
                scenario.Prediction.Snapshot.Board,
                CellKind.T,
                cells,
                lastLock.ClearedRows),
        ];

        var committed = scenario.Gate.Observe(
            Observed(
                scenario.Prediction.Snapshot.Board,
                101,
                clearedRows: lastLock.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates: candidates),
            allowRecovery: false);

        Equal(2, committed.PlacementTransitions.Count);
        var tCandidate = committed.PlacementTransitions.Single(
            static transition => transition.Piece == CellKind.T);
        var nonTCandidate = committed.PlacementTransitions.Single(
            static transition => transition.Piece == CellKind.I);
        NotNull(tCandidate.PoseEvidence);
        NotNull(tCandidate.SpinEvidence);
        True(tCandidate.SpinEvidence!.LastSuccessfulActionWasRotation);
        True(nonTCandidate.PoseEvidence is null);
        True(nonTCandidate.SpinEvidence is null);
    }

    private static void HighRotateHardDropEvidenceRebasesToReachableVisualEdge()
    {
        var before = new BoardSnapshot();
        var gate = SeedVisualGate(before);
        var tracker = Synchronized(CellKind.T);
        tracker.SeedBoard(before, 11);
        var rotation = tracker.ApplyInput(Down(GameAction.RotateClockwise, 12));
        Equal(TrackingEventKind.Rotated, rotation.Kind);
        var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        var lastLock = NotNull(prediction.Snapshot.LastLock);
        var pending = Begin(gate, prediction);
        var inputSpin = NotNull(pending.SpinEvidence);
        True(inputSpin.LastSuccessfulActionWasRotation);
        False(Equals(inputSpin.FinalOrigin, inputSpin.RotationEndOrigin));

        var cells = ToCorePoints(lastLock.LockedCells);
        var committed = gate.Observe(
            Observed(
                prediction.Snapshot.Board,
                101,
                clearedRows: lastLock.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [
                    new BoardPlacementCandidate(
                        before,
                        prediction.Snapshot.Board,
                        CellKind.T,
                        cells,
                        lastLock.ClearedRows),
                ]),
            allowRecovery: false);

        Equal(1, committed.PlacementTransitions.Count);
        var placement = committed.PlacementTransitions.Single();
        NotNull(placement.PoseEvidence);
        NotNull(placement.SpinEvidence);
        True(placement.SpinEvidence!.LastSuccessfulActionWasRotation);
        Equal(placement.SpinEvidence.FinalOrigin,
            placement.SpinEvidence.RotationEndOrigin);
        Equal(inputSpin.FinalRotationKick,
            placement.SpinEvidence.FinalRotationKick);

        var analysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed);
        var recognition = analysis.SpinRecognition.Candidates.Single();
        Equal(SpinEvidenceSource.InputReconciled, recognition.EvidenceSource);
        Equal(SpinRecognitionStatus.NotSpin, recognition.Status);
        False(analysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MissingRotationEvidence));
    }

    private static void HighRotateHardDropTstRemainsConfirmedEndToEnd()
    {
        const int axis = 4;
        const int referenceRow = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        CoreGridPoint[] cells =
        [
            new(axis, referenceRow),
            new(axis, referenceRow + 1),
            new(axis, referenceRow + 2),
            new(axis + 1, referenceRow + 1),
        ];
        before = FillAllExcept(before, referenceRow, axis);
        before = FillAllExcept(before, referenceRow + 1, axis, axis + 1);
        before = FillAllExcept(before, referenceRow + 2, axis);
        // The two-cell overhang blocks the earlier SRS tests while leaving a
        // side path to the pre-rotation Spawn pose. This makes the final
        // (-1,-2) kick a genuine, spawn-reachable TST edge rather than a
        // geometrically sealed three-line fill.
        before = before
            .WithCell(axis, referenceRow + 4, CellKind.Garbage)
            .WithCell(axis, referenceRow + 5, CellKind.Garbage);

        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            cells);
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        SequenceEqual(new[] { 4, 5, 6 }, simulation.ClearedRows);
        True(TetrioParity.Core.Gameplay.TetrominoGeometry.TryResolveTPose(
            cells,
            TetrioParity.Core.Gameplay.EvidenceConfidence.GeometryDerived,
            out var resolvedPose));
        var pose = resolvedPose ?? throw new InvalidOperationException(
            "The genuine TST cells did not resolve to a T pose.");
        var reachable = new TetrioParity.Core.Gameplay.ReachableLockEnumerator()
            .Enumerate(
                before,
                CellKind.T,
                TetrioParity.Core.Gameplay.MovementRuleProfile.TetrioSrsPlus);
        var reachablePose = reachable.Locks.FirstOrDefault(candidate =>
            candidate.Pose.Rotation == pose.Rotation &&
            candidate.Pose.OriginX == pose.OriginX &&
            candidate.Pose.OriginY == pose.OriginY);
        if (reachablePose is null)
        {
            var localEdges = new TetrioParity.Core.Gameplay.FinalRotationEdgeResolver()
                .FindIncomingEdges(
                    before,
                    pose,
                    TetrioParity.Core.Gameplay.MovementRuleProfile.TetrioSrsPlus);
            throw new InvalidOperationException(
                $"The genuine TST pose was not spawn reachable: rotation={pose.Rotation}, " +
                $"origin=({pose.OriginX},{pose.OriginY}), locks={reachable.Locks.Count}, " +
                $"localEdges=[{string.Join(';', localEdges.Select(candidate =>
                    $"{candidate.KickEvidence.From}>{candidate.KickEvidence.To}:" +
                    $"{candidate.KickEvidence.Offset}:#{candidate.KickEvidence.OverallAttemptIndex}"))}], " +
                $"near=[{string.Join(';', reachable.Locks.Where(candidate =>
                    Math.Abs(candidate.Pose.OriginX - pose.OriginX) <= 2 &&
                    Math.Abs(candidate.Pose.OriginY - pose.OriginY) <= 3).Select(candidate =>
                    $"{candidate.Pose.Rotation}@{candidate.Pose.OriginX},{candidate.Pose.OriginY}"))}].");
        }
        var edge = reachablePose.RotationEndEdges.FirstOrDefault() ??
            throw new InvalidOperationException(
                "The genuine TST pose had no reachable final rotation edge.");
        var kick = edge.KickEvidence;
        var finalOrigin = new CoreGridPoint(pose.OriginX, pose.OriginY);
        var staleRotationEnd = new CoreGridPoint(pose.OriginX, pose.OriginY + 8);
        var evidence = new SpinEvidence
        {
            LastSuccessfulActionWasRotation = true,
            FinalRotationQuarterTurns = (int)pose.Rotation,
            FinalOrigin = finalOrigin,
            FromRotationQuarterTurns = (int)kick.From,
            RotationEndOrigin = staleRotationEnd,
            KickIndex = kick.OverallAttemptIndex,
            RotationKickOffset = kick.Offset,
            DirectExcludedKickIndex = kick.DirectExcludedIndex,
            MovementRuleProfileId = kick.MovementProfileId,
            FinalRotationKick = kick,
        };

        var gate = SeedVisualGate(before);
        var signal = Down(GameAction.HardDrop, 100);
        var lockResult = new LockResult(
            CellKind.T,
            cells.Select(static cell =>
                new TetrioParity.Tracking.GridPoint(cell.X, cell.Y)).ToArray(),
            simulation.ClearedRows,
            evidence);
        var prediction = new TrackingUpdate(
            TrackingEventKind.LinesCleared,
            new BoardTrackerSnapshot(
                after,
                ActivePiece: null,
                HeldPiece: null,
                HoldContainsUnknownPiece: false,
                HoldAvailable: true,
                NextQueue: Array.Empty<CellKind>(),
                SyncState: TrackerSyncState.Tracking,
                HasAuthoritativeBoard: true,
                AwaitingQueueRefresh: true,
                LastInput: signal,
                LastLock: lockResult,
                Revision: 1,
                TimestampTicks: 100),
            "Synthetic high-rotation TST prediction.");
        var pending = gate.BeginLock(signal, prediction) ??
            throw new InvalidOperationException("The synthetic TST lock was not queued.");
        Equal(1L, pending.Generation);
        Equal(staleRotationEnd, NotNull(pending.SpinEvidence).RotationEndOrigin);

        var committed = gate.Observe(
            Observed(
                after,
                101,
                clearedRows: simulation.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [
                    new BoardPlacementCandidate(
                        before,
                        after,
                        CellKind.T,
                        cells,
                        simulation.ClearedRows),
                ]),
            allowRecovery: false);

        var placement = committed.PlacementTransition ??
            throw new InvalidOperationException(
                $"The visual TST did not retain a placement: {committed.Detail}");
        var reconciled = placement.SpinEvidence ??
            throw new InvalidOperationException(
                $"The visual TST rejected rotation evidence: " +
                $"[{string.Join(',', placement.RejectedSpinEvidence.Select(item => item.Reason))}].");
        Equal(finalOrigin, reconciled.FinalOrigin);
        Equal(finalOrigin, reconciled.RotationEndOrigin);
        Equal(kick, reconciled.FinalRotationKick);
        Equal(0, placement.RejectedSpinEvidence.Count);

        var analysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed, expectedAxisColumn: axis);
        Equal(SpinRecognitionConsensus.ConfirmedFull,
            analysis.SpinRecognition.Consensus);
        var recognition = analysis.SpinRecognition.Candidates.Single();
        Equal(SpinRecognitionStatus.ConfirmedFull, recognition.Status);
        Equal(SpinEvidenceSource.InputReconciled, recognition.EvidenceSource);
        Equal(TetrioParity.Core.Gameplay.TSpinClassification.Full,
            NotNull(recognition.RuleResult).Classification);
        Equal(2, recognition.RuleResult!.OccupiedFrontCornerCount);
        var terrain = NotNull(analysis.TerrainTransition);
        Equal(3, terrain.Results.Single().ActualClearCount);
        Equal(SpinClearDisplayKind.Triple, terrain.Results.Single().DisplayKind);
        Equal(TransitionScopeStatus.ExactAffine,
            terrain.Results.Single().ScopeStatus);
    }

    private static void AmbiguousVisualCandidatesArePreservedWithoutFirstSelection()
    {
        var fixture = CreateTssFixture();
        var gate = SeedVisualGate(fixture.Before);
        var tCandidate = Candidate(fixture, CellKind.T);
        // Deliberately advertise the same occupancy under another piece. The
        // authority gate must retain that ambiguity; exact T geometry belongs
        // to the unified engine and must not turn a mixed batch into a T-only one.
        var iCandidate = Candidate(fixture, CellKind.I);
        var duplicateT = Candidate(fixture, CellKind.T);
        var committed = gate.Observe(
            Observed(
                fixture.After,
                20,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [iCandidate, duplicateT, tCandidate]),
            allowRecovery: false);

        True(committed.IsCommitted);
        Equal(2, committed.PlacementTransitions.Count);
        True(committed.PlacementTransition is null);
        SetEqual(
            new[] { CellKind.I, CellKind.T },
            committed.PlacementTransitions.Select(static transition => transition.Piece));
        True(committed.PlacementTransitions.All(transition =>
            transition.PlacedCells.ToHashSet().SetEquals(fixture.PlacedCells)));
    }

    private static void UnsafeVisualCandidatesFailClosed()
    {
        var fixture = CreateTssFixture();

        var wrongClearsGate = SeedVisualGate(fixture.Before);
        var wrongClears = new BoardPlacementCandidate(
            fixture.Before,
            fixture.After,
            CellKind.T,
            fixture.PlacedCells,
            [fixture.ReferenceRow + 1]);
        var wrongClearsCommit = wrongClearsGate.Observe(
            Observed(
                fixture.After,
                20,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates:
                [Candidate(fixture, CellKind.T), wrongClears]),
            allowRecovery: false);
        True(wrongClearsCommit.IsCommitted);
        Equal(0, wrongClearsCommit.PlacementTransitions.Count);
        True(wrongClearsCommit.PlacementTransition is null);

        var predicted = BeginTsdScenario();
        var predictedCells = ToCorePoints(
            NotNull(predicted.Prediction.Snapshot.LastLock).LockedCells);
        var malformedAdvertisedCandidate = new BoardPlacementCandidate(
            predicted.Before,
            predicted.Prediction.Snapshot.Board,
            CellKind.T,
            predictedCells,
            [3]);
        var predictedCommit = predicted.Gate.Observe(
            Observed(
                predicted.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates: [malformedAdvertisedCandidate]),
            allowRecovery: false);
        Equal(BoardCommitOutcome.ConfirmedPrediction, predictedCommit.Outcome);
        True(predictedCommit.IsCommitted);
        Equal(0, predictedCommit.PlacementTransitions.Count);
        True(predictedCommit.PlacementTransition is null);

        var multiGate = SeedVisualGate(fixture.Before);
        var multiCommit = multiGate.Observe(
            Observed(
                fixture.After,
                30,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2,
                placementCandidates: [Candidate(fixture, CellKind.T)]),
            allowRecovery: false);
        True(multiCommit.IsCommitted);
        Equal(0, multiCommit.PlacementTransitions.Count);

        var garbageGate = SeedVisualGate(fixture.Before);
        var garbageCommit = garbageGate.Observe(
            Observed(
                fixture.After,
                40,
                clearedRows: fixture.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                parentBoardRevision: 1,
                boardRevision: 2,
                garbageRowsAdded: 1,
                placementCandidates: [Candidate(fixture, CellKind.T)]),
            allowRecovery: false);
        True(garbageCommit.IsCommitted);
        Equal(0, garbageCommit.PlacementTransitions.Count);
    }

    private static void FourRapidLocksCommitInGenerationOrder()
    {
        var gate = SeedGate(out var tracker, out _);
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
            var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, hardDropTicks[index]));
            predictions.Add(prediction);
            var pending = Begin(gate, prediction);
            Equal(index + 1L, pending.Generation);
            if (index < refreshes.Length)
            {
                tracker.ApplyNext(Next(refreshes[index], hardDropTicks[index] + 1));
            }
        }

        Equal(4, gate.PendingCount);
        for (var index = 0; index < predictions.Count; index++)
        {
            var result = gate.Observe(
                Observed(predictions[index].Snapshot.Board, hardDropTicks[index] + 2),
                allowRecovery: false);
            Equal(BoardCommitOutcome.ConfirmedPrediction, result.Outcome);
            True(result.IsCommitted);
            Equal(index + 1L, result.Generation);
            Same(predictions[index].Snapshot.Board, NotNull(gate.CommittedBoard));
            Equal(predictions.Count - index - 1, gate.PendingCount);
        }
    }

    private static void LegalLineageCommitsOldestOfMultiplePendingLocks()
    {
        var gate = SeedGate(out var tracker, out _);
        var first = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        Begin(gate, first);
        tracker.ApplyNext(Next([CellKind.L, CellKind.O, CellKind.S, CellKind.Z, CellKind.T], 101));
        var second = tracker.ApplyInput(Down(GameAction.HardDrop, 350));
        Begin(gate, second);

        var visualOne = HorizontalI(6);
        var firstCommit = gate.Observe(
            Observed(
                visualOne,
                351,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        True(firstCommit.IsCommitted);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, firstCommit.Outcome);
        Equal(1L, firstCommit.Generation);
        Equal(1, gate.PendingCount);
        Equal(2L, gate.CommittedVisualRevision);
        Same(visualOne, NotNull(gate.CommittedBoard));

        var visualTwo = AddO(visualOne, 0);
        var secondCommit = gate.Observe(
            Observed(
                visualTwo,
                352,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);

        True(secondCommit.IsCommitted);
        Equal(2L, secondCommit.Generation);
        Equal(0, gate.PendingCount);
        Equal(3L, gate.CommittedVisualRevision);
        Same(visualTwo, NotNull(gate.CommittedBoard));
    }

    private static void MultiPlacementSpanConsumesAllPendingLocks()
    {
        var gate = SeedGate(out _, out _);
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100)));
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 200)));
        var final = AddO(HorizontalI(6), 0);

        var result = gate.Observe(
            Observed(
                final,
                201,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2),
            allowRecovery: false);

        True(result.IsCommitted);
        Equal(BoardCommitOutcome.AcceptedLegalRecovery, result.Outcome);
        Equal(2L, result.Generation);
        Equal(0, gate.PendingCount);
        Equal(3L, gate.CommittedVisualRevision);
        Same(final, NotNull(gate.CommittedBoard));
    }
    private static void MultiPlacementSpanLeavesFuturePendingLock()
    {
        var gate = SeedGate(out _, out _);
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100)));
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 300)));
        var spanBoard = AddO(HorizontalI(6), 0);

        var span = gate.Observe(
            Observed(
                spanBoard,
                200,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2),
            allowRecovery: false);

        True(span.IsCommitted);
        Equal(1L, span.Generation);
        Equal(1, gate.PendingCount);

        var successor = AddO(spanBoard, 3);
        var later = gate.Observe(
            Observed(
                successor,
                301,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 4,
                parentBoardRevision: 3,
                boardRevision: 4),
            allowRecovery: false);
        True(later.IsCommitted);
        Equal(2L, later.Generation);
        Equal(0, gate.PendingCount);
        Same(successor, NotNull(gate.CommittedBoard));
    }
    private static void VisualTransitionsCommitBeforeLateInputCallbacks()
    {
        var gate = SeedGate(out _, out _);
        var visualOne = HorizontalI(6);
        var visualTwo = AddO(visualOne, 0);

        var earlyOne = gate.Observe(
            Observed(
                visualOne,
                101,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        var earlyTwo = gate.Observe(
            Observed(
                visualTwo,
                351,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);

        True(earlyOne.IsCommitted);
        True(earlyTwo.IsCommitted);
        Equal(0L, earlyOne.Generation);
        Equal(0L, earlyTwo.Generation);
        Equal(0, gate.BufferedObservationCount);
        Same(visualTwo, NotNull(gate.CommittedBoard));

        True(gate.BeginLock(Down(GameAction.HardDrop, 100)) is null);
        True(gate.BeginLock(Down(GameAction.HardDrop, 350)) is null);
        Equal(0, gate.PendingCount);
    }

    private static void NaturalVisualLockDoesNotStealLaterHardDrop()
    {
        var gate = SeedGate(out _, out _);
        var visualTicks = Stopwatch.Frequency;
        var visual = HorizontalI(6);
        var committed = gate.Observe(
            Observed(
                visual,
                visualTicks,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        True(committed.IsCommitted);

        var laterInputTicks = visualTicks + (Stopwatch.Frequency / 4);
        var pending = NotNull(gate.BeginLock(Down(GameAction.HardDrop, laterInputTicks)));
        Equal(1L, pending.Generation);
        Equal(1, gate.PendingCount);
    }

    private static void MissingParentWaitsAndThenDrainsInOrder()
    {
        var gate = SeedGate(out _, out _);
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100)));
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 350)));
        var visualOne = HorizontalI(6);
        var visualTwo = AddO(visualOne, 0);

        var future = gate.Observe(
            Observed(
                visualTwo,
                351,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);
        Equal(BoardCommitOutcome.BufferedForOrdering, future.Outcome);
        False(future.IsCommitted);
        Equal(2, gate.PendingCount);
        Equal(1, gate.BufferedObservationCount);

        var parent = gate.Observe(
            Observed(
                visualOne,
                352,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        True(parent.IsCommitted);
        Equal(1L, parent.Generation);

        var drained = NotNull(gate.TryCommitBuffered());
        True(drained.IsCommitted);
        Equal(2L, drained.Generation);
        Equal(0, gate.PendingCount);
        Equal(0, gate.BufferedObservationCount);
        Same(visualTwo, NotNull(gate.CommittedBoard));
    }

    private static void MissingParentHasFiniteObservationBudget()
    {
        var gate = SeedGate(out _, out _);
        for (var index = 0; index < 4; index++)
        {
            NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100 + index * 100)));
        }

        var visualThree = AddO(HorizontalI(6), 0);
        var visualFour = AddO(visualThree, 2);
        var visualFive = AddO(visualFour, 4);
        var visualSix = AddO(visualFive, 0, 2);
        var gapBoards = new[] { visualThree, visualFour, visualFive, visualSix };

        for (var index = 0; index < gapBoards.Length - 1; index++)
        {
            var revision = index + 3;
            var waiting = gate.Observe(
                Observed(
                    gapBoards[index],
                    500 + index,
                    evidence: BoardEvidenceKind.LegalPlacement,
                    queueEpoch: revision,
                    parentBoardRevision: revision - 1,
                    boardRevision: revision),
                allowRecovery: false);
            Equal(BoardCommitOutcome.BufferedForOrdering, waiting.Outcome);
            False(waiting.IsCommitted);
            False(gate.RequiresHistoryRecovery);
        }

        var historyLost = gate.Observe(
            Observed(
                visualSix,
                503,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 6,
                parentBoardRevision: 5,
                boardRevision: 6),
            allowRecovery: false);

        Equal(BoardCommitOutcome.HistoryLost, historyLost.Outcome);
        False(historyLost.IsCommitted);
        True(historyLost.PlacementTransition is null);
        True(gate.RequiresHistoryRecovery);
        Equal(0, gate.PendingCount);
        Equal(0, gate.BufferedObservationCount);
        True(gate.BeginLock(Down(GameAction.HardDrop, 600)) is null);

        var latched = gate.Observe(
            Observed(
                HorizontalI(6),
                601,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        Equal(BoardCommitOutcome.HistoryLost, latched.Outcome);
        True(latched.PlacementTransition is null);

        gate.Reset();
        False(gate.RequiresHistoryRecovery);
        var reseeded = gate.Observe(
            Observed(
                visualSix,
                602,
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 6,
                parentBoardRevision: 0,
                boardRevision: 6,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, reseeded.Outcome);
        True(reseeded.IsCommitted);
        True(reseeded.PlacementTransition is null);
    }

    private static void StaleVisualTransitionCannotConsumePendingLock()
    {
        var gate = SeedGate(out _, out _);
        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 100)));
        var visualOne = HorizontalI(6);
        var first = gate.Observe(
            Observed(
                visualOne,
                101,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        True(first.IsCommitted);

        NotNull(gate.BeginLock(Down(GameAction.HardDrop, 200)));
        var staleBoard = AddO(visualOne, 0);
        var stale = gate.Observe(
            Observed(
                staleBoard,
                201,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        Equal(BoardCommitOutcome.RejectedOutOfOrder, stale.Outcome);
        False(stale.IsCommitted);
        Equal(1, gate.PendingCount);
        Same(visualOne, NotNull(gate.CommittedBoard));
    }

    private static (
        AuthoritativeBoardCommitGate Gate,
        BoardSnapshot Before,
        TrackingUpdate Prediction,
        PendingBoardCommit Pending) BeginTsdScenario()
    {
        var before = BoardSnapshot.FromBottomRows(
            "####.#####",
            "####.#####",
            "####.#####",
            "####.#####",
            "####.#####",
            "###...####",
            "...#......");
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            Observed(
                before,
                10,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = Synchronized(CellKind.T);
        tracker.SeedBoard(before, 11);
        tracker.ApplyInput(Down(GameAction.RotateClockwise, 12));
        for (var index = 0; index < 30; index++)
        {
            tracker.ApplyInput(Down(GameAction.SoftDrop, 20 + index));
        }

        tracker.ApplyInput(Down(GameAction.RotateClockwise, 90));
        var prediction = tracker.ApplyInput(Down(GameAction.HardDrop, 100));
        if (prediction.Kind != TrackingEventKind.LinesCleared)
        {
            var lastLock = NotNull(prediction.Snapshot.LastLock);
            throw new InvalidOperationException(
                $"Expected a two-line T placement; got {prediction.Kind}, " +
                $"cells=[{string.Join(',', lastLock.LockedCells)}], " +
                $"clears=[{string.Join(',', lastLock.ClearedRows)}].");
        }
        SequenceEqual(new[] { 4, 5 }, NotNull(prediction.Snapshot.LastLock).ClearedRows);
        var pending = Begin(gate, prediction);
        return (gate, before, prediction, pending);
    }

    private static VisualTssFixture CreateTssFixture()
    {
        const int axis = 4;
        const int referenceRow = 2;
        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        before = FillAllExcept(before, referenceRow, 4, 5, 6);
        CoreGridPoint[] placedCells =
        [
            new(4, referenceRow),
            new(5, referenceRow),
            new(6, referenceRow),
            new(5, referenceRow + 1),
        ];
        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        SequenceEqual(new[] { referenceRow }, simulation.ClearedRows);
        return new VisualTssFixture(
            before,
            after,
            placedCells,
            [referenceRow],
            axis,
            referenceRow);
    }

    private static AuthoritativeBoardCommitGate SeedVisualGate(BoardSnapshot before)
    {
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            Observed(
                before,
                10,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);
        return gate;
    }

    private static BoardPlacementCandidate Candidate(
        VisualTssFixture fixture,
        CellKind piece) =>
        new(
            fixture.Before,
            fixture.After,
            piece,
            fixture.PlacedCells,
            fixture.ClearedRows);

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot board,
        int row,
        params int[] emptyColumns)
    {
        var empty = emptyColumns.ToHashSet();
        var result = board;
        for (var x = 0; x < board.Width; x++)
        {
            if (!empty.Contains(x))
            {
                result = result.WithCell(x, row, CellKind.Garbage);
            }
        }

        return result;
    }

    private static AuthoritativeBoardCommitGate SeedGate(
        out DeterministicBoardTracker tracker,
        out BoardSnapshot initial)
    {
        initial = new BoardSnapshot();
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            Observed(
                initial,
                10,
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1),
            allowRecovery: false);
        Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);
        tracker = Synchronized(CellKind.I);
        tracker.SeedBoard(initial, 11);
        return gate;
    }

    private static PendingBoardCommit Begin(
        AuthoritativeBoardCommitGate gate,
        TrackingUpdate prediction) =>
        NotNull(gate.BeginLock(NotNull(prediction.Snapshot.LastInput), prediction));
    private static DeterministicBoardTracker Synchronized(CellKind active)
    {
        var tracker = new DeterministicBoardTracker();
        tracker.ApplyNext(Next([active, CellKind.J, CellKind.L, CellKind.O, CellKind.S], 1));
        tracker.ApplyNext(Next([CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z], 2));
        tracker.SeedBoard(new BoardSnapshot(), 3);
        return tracker;
    }

    private static BoardObservation Observed(
        BoardSnapshot board,
        long ticks,
        IReadOnlyList<int>? clearedRows = null,
        BoardEvidenceKind evidence = BoardEvidenceKind.Unspecified,
        long queueEpoch = 0,
        long parentBoardRevision = 0,
        long boardRevision = 0,
        int placementCount = 1,
        int garbageRowsAdded = 0,
        IReadOnlyList<BoardPlacementCandidate>? placementCandidates = null)
    {
        return new BoardObservation(
            board,
            1.0,
            ticks,
            "commit-gate-test",
            clearedRows,
            evidence,
            queueEpoch,
            parentBoardRevision,
            boardRevision,
            SessionId: 0,
            PlacementCount: placementCount,
            GarbageRowsAdded: garbageRowsAdded)
        {
            PlacementCandidates = placementCandidates ??
                Array.Empty<BoardPlacementCandidate>(),
        };
    }

    private static BoardSnapshot HorizontalI(int startX)
    {
        var board = new BoardSnapshot();
        for (var x = startX; x < startX + 4; x++)
        {
            board = board.WithCell(x, 0, CellKind.I);
        }

        return board;
    }

    private static BoardSnapshot GarbageRow(int holeColumn)
    {
        var board = new BoardSnapshot();
        for (var x = 0; x < BoardSnapshot.StandardWidth; x++)
        {
            if (x != holeColumn)
            {
                board = board.WithCell(x, 0, CellKind.Garbage);
            }
        }

        return board;
    }

    private static BoardSnapshot AddO(BoardSnapshot board, int startX) =>
        AddO(board, startX, startY: 0);

    private static BoardSnapshot AddO(BoardSnapshot board, int startX, int startY) =>
        board
            .WithCell(startX, startY, CellKind.O)
            .WithCell(startX + 1, startY, CellKind.O)
            .WithCell(startX, startY + 1, CellKind.O)
            .WithCell(startX + 1, startY + 1, CellKind.O);

    private static NextObservation Next(IReadOnlyList<CellKind> queue, long ticks) =>
        new(queue, 1.0, ticks, "commit-gate-test");

    private static InputSignal Down(GameAction action, long ticks) =>
        new(action, KeyTransition.Down, ticks);

    private static int OccupiedCount(BoardSnapshot board)
    {
        var count = 0;
        for (var y = 0; y < board.Height; y++)
        {
            for (var x = 0; x < board.Width; x++)
            {
                count += board.IsOccupied(x, y) ? 1 : 0;
            }
        }

        return count;
    }

    private static void Same(BoardSnapshot expected, BoardSnapshot actual)
    {
        for (var y = 0; y < expected.Height; y++)
        {
            for (var x = 0; x < expected.Width; x++)
            {
                Equal(expected[x, y], actual[x, y]);
            }
        }
    }

    private static T NotNull<T>(T? value)
        where T : class => value ?? throw new InvalidOperationException("Expected non-null value.");

    private static void True(bool condition)
    {
        if (!condition)
        {
            throw new InvalidOperationException("Expected true.");
        }
    }

    private static void False(bool condition) => True(!condition);

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"Expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    private static void SetEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.ToHashSet().SetEquals(actual))
        {
            throw new InvalidOperationException(
                $"Expected set [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    private static PtVector ToRaw(ParityAnalysis analysis) =>
        new(analysis.EvenWidthSide.Difference, analysis.OddWidthSide.Difference);

    private static IReadOnlyList<CoreGridPoint> ToCorePoints(
        IReadOnlyList<TetrioParity.Tracking.GridPoint> points) =>
        points.Select(point => new CoreGridPoint(point.X, point.Y)).ToArray();

    private sealed record VisualTssFixture(
        BoardSnapshot Before,
        BoardSnapshot After,
        CoreGridPoint[] PlacedCells,
        int[] ClearedRows,
        int Axis,
        int ReferenceRow);

    private sealed class ReplayEvidenceProvider(
        Func<SpinEvidenceContext, SpinEvidenceContext>? contextSelector = null,
        Func<SpinEvidence, SpinEvidence>? evidenceSelector = null)
        : ICandidateSpinEvidenceProvider
    {
        public int Calls { get; private set; }

        public CandidateSpinEvidenceEnvelope? Resolve(
            BoardObservation observation,
            BoardPlacementCandidate candidate,
            TetrioParity.Core.Gameplay.PlacementPoseEvidence visualPose,
            SpinEvidenceContext expectedContext)
        {
            _ = observation;
            Calls++;
            var reachable = new TetrioParity.Core.Gameplay.ReachableLockEnumerator()
                .Enumerate(
                    candidate.BeforeBoard,
                    CellKind.T,
                    TetrioParity.Core.Gameplay.MovementRuleProfile.TetrioSrsPlus);
            var lockPose = reachable.Locks.FirstOrDefault(item =>
                item.Pose.Rotation == visualPose.Rotation &&
                item.Pose.OriginX == visualPose.OriginX &&
                item.Pose.OriginY == visualPose.OriginY);
            var edge = lockPose?.RotationEndEdges.FirstOrDefault();
            if (edge is null)
            {
                return null;
            }

            var kick = edge.KickEvidence;
            var origin = new CoreGridPoint(visualPose.OriginX, visualPose.OriginY);
            var evidence = new SpinEvidence
            {
                Provenance = SpinEvidenceProvenance.ReplayMetadata,
                LastSuccessfulActionWasRotation = true,
                FinalRotationQuarterTurns = (int)visualPose.Rotation,
                FinalOrigin = origin,
                FromRotationQuarterTurns = (int)kick.From,
                RotationEndOrigin = origin,
                KickIndex = kick.OverallAttemptIndex,
                RotationKickOffset = kick.Offset,
                DirectExcludedKickIndex = kick.DirectExcludedIndex,
                MovementRuleProfileId = kick.MovementProfileId,
                FinalRotationKick = kick,
            };
            return new CandidateSpinEvidenceEnvelope(
                evidenceSelector?.Invoke(evidence) ?? evidence,
                contextSelector?.Invoke(expectedContext) ?? expectedContext);
        }
    }

    private sealed class CountingKickProvider(string profileId)
        : TetrioParity.Core.Gameplay.IRotationKickProvider
    {
        public string ProfileId { get; } = profileId;

        public int Calls { get; private set; }

        public IReadOnlyList<TetrioParity.Core.Gameplay.RotationKickAttempt>
            GetKickAttempts(
                CellKind piece,
                TetrioParity.Core.Gameplay.RotationState from,
                TetrioParity.Core.Gameplay.RotationState to)
        {
            _ = piece;
            _ = from;
            _ = to;
            Calls++;
            throw new InvalidOperationException(
                "Unsupported recognition profiles must be rejected before kick lookup.");
        }
    }

    private static void Throws<TException>(Action action)
        where TException : Exception
    {
        try
        {
            action();
        }
        catch (TException)
        {
            return;
        }

        throw new InvalidOperationException($"Expected {typeof(TException).Name}.");
    }
}
