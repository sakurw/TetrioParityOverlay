using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;
using static AuthoritativeCommitFixtures;

internal static class AuthoritativeCommitInputEvidenceTests
{
    internal static void ConfirmedTsdCarriesImmutableEngineReadyEvidence()
    {
        var scenario = AuthoritativeCommitFixtures.BeginTsdScenario();
        AuthoritativeCommitFixtures.SequenceEqual(new[] { 4, 5 }, scenario.Pending.ClearedRowsBeforeCollapse);
        AuthoritativeCommitFixtures.False(scenario.Pending.ClearedRowsBeforeCollapse is int[]);
        AuthoritativeCommitFixtures.Throws<NotSupportedException>(() =>
            ((IList<int>)scenario.Pending.ClearedRowsBeforeCollapse)[0] = 30);
        var lastLock = AuthoritativeCommitFixtures.NotNull(scenario.Prediction.Snapshot.LastLock);
        var predictedSpin = AuthoritativeCommitFixtures.NotNull(lastLock.SpinEvidence);
        AuthoritativeCommitFixtures.True(predictedSpin.LastSuccessfulActionWasRotation);
        AuthoritativeCommitFixtures.True(predictedSpin.KickIndex.HasValue);
        var originalCells = (TetrioParity.Tracking.GridPoint[])lastLock.LockedCells;
        var originalClears = (IList<int>)lastLock.ClearedRows;

        // BeginLock must snapshot tracker-owned collections rather than retaining
        // mutable aliases from the prediction snapshot.
        originalCells[0] = new TetrioParity.Tracking.GridPoint(-1, -1);
        originalClears[0] = 30;

        var committed = scenario.Gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                scenario.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);

        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, committed.Outcome);
        AuthoritativeCommitFixtures.True(committed.IsCommitted);
        AuthoritativeCommitFixtures.Equal<CellKind?>(CellKind.T, committed.LockedPiece);
        AuthoritativeCommitFixtures.False(committed.ClearedRowsBeforeCollapse is int[]);
        AuthoritativeCommitFixtures.Throws<NotSupportedException>(() =>
            ((IList<int>)committed.ClearedRowsBeforeCollapse)[0] = 0);
        var placement = AuthoritativeCommitFixtures.NotNull(committed.PlacementTransition);
        var committedSpin = AuthoritativeCommitFixtures.NotNull(placement.SpinEvidence);
        AuthoritativeCommitFixtures.True(committedSpin.LastSuccessfulActionWasRotation);
        AuthoritativeCommitFixtures.Equal(predictedSpin.FinalRotationQuarterTurns, committedSpin.FinalRotationQuarterTurns);
        AuthoritativeCommitFixtures.Equal(predictedSpin.FinalOrigin, committedSpin.FinalOrigin);
        AuthoritativeCommitFixtures.Equal(predictedSpin.KickIndex, committedSpin.KickIndex);
        AuthoritativeCommitFixtures.Same(scenario.Before, placement.BeforeBoard);
        AuthoritativeCommitFixtures.Same(scenario.Prediction.Snapshot.Board, placement.AfterBoard);
        AuthoritativeCommitFixtures.Equal(CellKind.T, placement.Piece);
        AuthoritativeCommitFixtures.SequenceEqual(new[] { 4, 5 }, placement.ClearedRows);
        AuthoritativeCommitFixtures.SetEqual(
            new[]
            {
                new CoreGridPoint(4, 4),
                new CoreGridPoint(3, 5),
                new CoreGridPoint(4, 5),
                new CoreGridPoint(5, 5),
            },
            placement.PlacedCells);
        AuthoritativeCommitFixtures.Throws<NotSupportedException>(() =>
            ((IList<CoreGridPoint>)placement.PlacedCells)[0] = new CoreGridPoint(0, 0));
        AuthoritativeCommitFixtures.Throws<NotSupportedException>(() =>
            ((IList<int>)placement.ClearedRows)[0] = 0);

        var transition = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(
                placement,
                [new ParityFrame(AxisColumn: 4, ReferenceRow: 4)]));
        AuthoritativeCommitFixtures.Equal(TransitionScopeStatus.ExactAffine, transition.ScopeStatus);
        AuthoritativeCommitFixtures.Equal(2, transition.ActualClearCount);
        AuthoritativeCommitFixtures.Equal(SpinClearDisplayKind.Double, transition.DisplayKind);
        AuthoritativeCommitFixtures.Equal(ProjectedTransitionClass.R0, transition.EventClass);
        AuthoritativeCommitFixtures.Equal(new PtVector(-2, 1), AuthoritativeCommitFixtures.ToRaw(AuthoritativeCommitFixtures.NotNull(transition.SourceParity)));
        AuthoritativeCommitFixtures.Equal(new PtVector(-1, 0), AuthoritativeCommitFixtures.ToRaw(AuthoritativeCommitFixtures.NotNull(transition.CanonicalPostParity)));
    }

    internal static void MissingVisualClearRowsSuppressesPlacementEvidence()
    {
        foreach (IReadOnlyList<int>? visualClears in new IReadOnlyList<int>?[]
                 {
                     null,
                     Array.Empty<int>(),
                 })
        {
            var scenario = AuthoritativeCommitFixtures.BeginTsdScenario();
            var committed = scenario.Gate.Observe(
                AuthoritativeCommitFixtures.Observed(
                    scenario.Prediction.Snapshot.Board,
                    101,
                    clearedRows: visualClears,
                    evidence: BoardEvidenceKind.LegalPlacement,
                    queueEpoch: 2,
                    parentBoardRevision: 1,
                    boardRevision: 2),
                allowRecovery: false);

            AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, committed.Outcome);
            AuthoritativeCommitFixtures.True(committed.IsCommitted);
            AuthoritativeCommitFixtures.True(committed.PlacementTransition is null);
            AuthoritativeCommitFixtures.SequenceEqual(Array.Empty<int>(), committed.ClearedRowsBeforeCollapse);
        }
    }

    internal static void MixedGarbageAndMultiPlacementSuppressPlacementEvidence()
    {
        var mixed = AuthoritativeCommitFixtures.BeginTsdScenario();
        var mixedCommit = mixed.Gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                mixed.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                garbageRowsAdded: 1),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, mixedCommit.Outcome);
        AuthoritativeCommitFixtures.True(mixedCommit.IsCommitted);
        AuthoritativeCommitFixtures.True(mixedCommit.PlacementTransition is null);
        AuthoritativeCommitFixtures.Equal(1, mixedCommit.PlacementCount);
        AuthoritativeCommitFixtures.Equal(1, mixedCommit.GarbageRowsAdded);
        AuthoritativeCommitFixtures.Equal(1L, mixedCommit.ParentBoardRevision);
        AuthoritativeCommitFixtures.Equal(2L, mixedCommit.BoardRevision);

        var multi = AuthoritativeCommitFixtures.BeginTsdScenario();
        var multiCommit = multi.Gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                multi.Prediction.Snapshot.Board,
                101,
                clearedRows: [4, 5],
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 1,
                boardRevision: 3,
                placementCount: 2),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.AcceptedLegalRecovery, multiCommit.Outcome);
        AuthoritativeCommitFixtures.True(multiCommit.IsCommitted);
        AuthoritativeCommitFixtures.True(multiCommit.PlacementTransition is null);
        AuthoritativeCommitFixtures.Equal(2, multiCommit.PlacementCount);
        AuthoritativeCommitFixtures.Equal(0, multiCommit.GarbageRowsAdded);
        AuthoritativeCommitFixtures.Equal(1L, multiCommit.ParentBoardRevision);
        AuthoritativeCommitFixtures.Equal(3L, multiCommit.BoardRevision);

        var initialGate = new AuthoritativeBoardCommitGate();
        var reseeded = initialGate.Observe(
            AuthoritativeCommitFixtures.Observed(
                mixed.Before,
                200,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, reseeded.Outcome);
        AuthoritativeCommitFixtures.True(reseeded.PlacementTransition is null);
    }

    internal static void ConsecutiveTPredictionsRetainGenerationSpecificEvidence()
    {
        var initial = new BoardSnapshot();
        var gate = new AuthoritativeBoardCommitGate();
        var seeded = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                initial,
                10,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.InitialConsensus,
                queueEpoch: 1,
                parentBoardRevision: 0,
                boardRevision: 1,
                placementCount: 0),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.InitialSeed, seeded.Outcome);

        var tracker = new DeterministicBoardTracker();
        tracker.ApplyNext(AuthoritativeCommitFixtures.Next(
            [CellKind.T, CellKind.T, CellKind.J, CellKind.L, CellKind.O],
            1));
        tracker.ApplyNext(AuthoritativeCommitFixtures.Next(
            [CellKind.T, CellKind.J, CellKind.L, CellKind.O, CellKind.S],
            2));
        tracker.SeedBoard(initial, 11);

        var firstPrediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        var firstPending = AuthoritativeCommitFixtures.Begin(gate, firstPrediction);
        tracker.ApplyNext(AuthoritativeCommitFixtures.Next(
            [CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z],
            101));
        var secondPrediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 200));
        var secondPending = AuthoritativeCommitFixtures.Begin(gate, secondPrediction);

        AuthoritativeCommitFixtures.Equal(1L, firstPending.Generation);
        AuthoritativeCommitFixtures.Equal(2L, secondPending.Generation);
        AuthoritativeCommitFixtures.Same(initial, firstPending.BoardBeforeLock);
        AuthoritativeCommitFixtures.Same(firstPrediction.Snapshot.Board, secondPending.BoardBeforeLock);
        AuthoritativeCommitFixtures.Equal(2, gate.PendingCount);

        var firstCommit = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                firstPrediction.Snapshot.Board,
                201,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, firstCommit.Outcome);
        AuthoritativeCommitFixtures.Equal(1L, firstCommit.Generation);
        var firstPlacement = AuthoritativeCommitFixtures.NotNull(firstCommit.PlacementTransition);
        AuthoritativeCommitFixtures.Same(initial, firstPlacement.BeforeBoard);
        AuthoritativeCommitFixtures.Same(firstPrediction.Snapshot.Board, firstPlacement.AfterBoard);
        AuthoritativeCommitFixtures.Equal(CellKind.T, firstPlacement.Piece);
        AuthoritativeCommitFixtures.SetEqual(AuthoritativeCommitFixtures.ToCorePoints(AuthoritativeCommitFixtures.NotNull(firstPrediction.Snapshot.LastLock).LockedCells),
            firstPlacement.PlacedCells);
        AuthoritativeCommitFixtures.SequenceEqual(Array.Empty<int>(), firstPlacement.ClearedRows);
        AuthoritativeCommitFixtures.Equal(1, gate.PendingCount);

        var secondCommit = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
                secondPrediction.Snapshot.Board,
                202,
                clearedRows: Array.Empty<int>(),
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 3,
                parentBoardRevision: 2,
                boardRevision: 3),
            allowRecovery: false);
        AuthoritativeCommitFixtures.Equal(BoardCommitOutcome.ConfirmedPrediction, secondCommit.Outcome);
        AuthoritativeCommitFixtures.Equal(2L, secondCommit.Generation);
        var secondPlacement = AuthoritativeCommitFixtures.NotNull(secondCommit.PlacementTransition);
        AuthoritativeCommitFixtures.Same(firstPlacement.AfterBoard, secondPlacement.BeforeBoard);
        AuthoritativeCommitFixtures.Same(secondPrediction.Snapshot.Board, secondPlacement.AfterBoard);
        AuthoritativeCommitFixtures.Equal(CellKind.T, secondPlacement.Piece);
        AuthoritativeCommitFixtures.SetEqual(AuthoritativeCommitFixtures.ToCorePoints(AuthoritativeCommitFixtures.NotNull(secondPrediction.Snapshot.LastLock).LockedCells),
            secondPlacement.PlacedCells);
        AuthoritativeCommitFixtures.SequenceEqual(Array.Empty<int>(), secondPlacement.ClearedRows);
        AuthoritativeCommitFixtures.Equal(0, gate.PendingCount);

        AuthoritativeCommitFixtures.False(firstPlacement.PlacedCells.SequenceEqual(secondPlacement.PlacedCells));
        AuthoritativeCommitFixtures.Same(firstPlacement.AfterBoard, secondPending.BoardBeforeLock);
    }

    internal static void CandidateSpecificInputEvidenceIsNotCopiedAcrossVisualAlternatives()
    {
        var scenario = AuthoritativeCommitFixtures.BeginTsdScenario();
        var lastLock = AuthoritativeCommitFixtures.NotNull(scenario.Prediction.Snapshot.LastLock);
        var cells = AuthoritativeCommitFixtures.ToCorePoints(lastLock.LockedCells);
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
            AuthoritativeCommitFixtures.Observed(
                scenario.Prediction.Snapshot.Board,
                101,
                clearedRows: lastLock.ClearedRows,
                evidence: BoardEvidenceKind.LegalPlacement,
                queueEpoch: 2,
                parentBoardRevision: 1,
                boardRevision: 2,
                placementCandidates: candidates),
            allowRecovery: false);

        AuthoritativeCommitFixtures.Equal(2, committed.PlacementTransitions.Count);
        var tCandidate = committed.PlacementTransitions.Single(
            static transition => transition.Piece == CellKind.T);
        var nonTCandidate = committed.PlacementTransitions.Single(
            static transition => transition.Piece == CellKind.I);
        AuthoritativeCommitFixtures.NotNull(tCandidate.PoseEvidence);
        AuthoritativeCommitFixtures.NotNull(tCandidate.SpinEvidence);
        AuthoritativeCommitFixtures.True(tCandidate.SpinEvidence!.LastSuccessfulActionWasRotation);
        AuthoritativeCommitFixtures.True(nonTCandidate.PoseEvidence is null);
        AuthoritativeCommitFixtures.True(nonTCandidate.SpinEvidence is null);
    }

    internal static void HighRotateHardDropEvidenceRebasesToReachableVisualEdge()
    {
        var before = new BoardSnapshot();
        var gate = AuthoritativeCommitFixtures.SeedVisualGate(before);
        var tracker = AuthoritativeCommitFixtures.Synchronized(CellKind.T);
        tracker.SeedBoard(before, 11);
        var rotation = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.RotateClockwise, 12));
        AuthoritativeCommitFixtures.Equal(TrackingEventKind.Rotated, rotation.Kind);
        var prediction = tracker.ApplyInput(AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100));
        var lastLock = AuthoritativeCommitFixtures.NotNull(prediction.Snapshot.LastLock);
        var pending = AuthoritativeCommitFixtures.Begin(gate, prediction);
        var inputSpin = AuthoritativeCommitFixtures.NotNull(pending.SpinEvidence);
        AuthoritativeCommitFixtures.True(inputSpin.LastSuccessfulActionWasRotation);
        AuthoritativeCommitFixtures.False(Equals(inputSpin.FinalOrigin, inputSpin.RotationEndOrigin));

        var cells = AuthoritativeCommitFixtures.ToCorePoints(lastLock.LockedCells);
        var committed = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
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

        AuthoritativeCommitFixtures.Equal(1, committed.PlacementTransitions.Count);
        var placement = committed.PlacementTransitions.Single();
        AuthoritativeCommitFixtures.NotNull(placement.PoseEvidence);
        AuthoritativeCommitFixtures.NotNull(placement.SpinEvidence);
        AuthoritativeCommitFixtures.True(placement.SpinEvidence!.LastSuccessfulActionWasRotation);
        AuthoritativeCommitFixtures.Equal(placement.SpinEvidence.FinalOrigin,
            placement.SpinEvidence.RotationEndOrigin);
        AuthoritativeCommitFixtures.Equal(inputSpin.FinalRotationKick,
            placement.SpinEvidence.FinalRotationKick);

        var analysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed);
        var recognition = analysis.SpinRecognition.Candidates.Single();
        AuthoritativeCommitFixtures.Equal(SpinEvidenceSource.InputReconciled, recognition.EvidenceSource);
        AuthoritativeCommitFixtures.Equal(SpinRecognitionStatus.NotSpin, recognition.Status);
        AuthoritativeCommitFixtures.False(analysis.SpinRecognition.Reasons.Contains(
            SpinRecognitionFailureReason.MissingRotationEvidence));
    }

    internal static void HighRotateHardDropTstRemainsConfirmedEndToEnd()
    {
        const int axis = 4;
        const int referenceRow = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = AuthoritativeCommitFixtures.FillAllExcept(before, y, axis);
        }

        CoreGridPoint[] cells =
        [
            new(axis, referenceRow),
            new(axis, referenceRow + 1),
            new(axis, referenceRow + 2),
            new(axis + 1, referenceRow + 1),
        ];
        before = AuthoritativeCommitFixtures.FillAllExcept(before, referenceRow, axis);
        before = AuthoritativeCommitFixtures.FillAllExcept(before, referenceRow + 1, axis, axis + 1);
        before = AuthoritativeCommitFixtures.FillAllExcept(before, referenceRow + 2, axis);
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
        AuthoritativeCommitFixtures.True(simulation.IsValid);
        var after = AuthoritativeCommitFixtures.NotNull(simulation.AfterBoard);
        AuthoritativeCommitFixtures.SequenceEqual(new[] { 4, 5, 6 }, simulation.ClearedRows);
        AuthoritativeCommitFixtures.True(TetrioParity.Core.Gameplay.TetrominoGeometry.TryResolveTPose(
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

        var gate = AuthoritativeCommitFixtures.SeedVisualGate(before);
        var signal = AuthoritativeCommitFixtures.Down(GameAction.HardDrop, 100);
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
        AuthoritativeCommitFixtures.Equal(1L, pending.Generation);
        AuthoritativeCommitFixtures.Equal(staleRotationEnd, AuthoritativeCommitFixtures.NotNull(pending.SpinEvidence).RotationEndOrigin);

        var committed = gate.Observe(
            AuthoritativeCommitFixtures.Observed(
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
        AuthoritativeCommitFixtures.Equal(finalOrigin, reconciled.FinalOrigin);
        AuthoritativeCommitFixtures.Equal(finalOrigin, reconciled.RotationEndOrigin);
        AuthoritativeCommitFixtures.Equal(kick, reconciled.FinalRotationKick);
        AuthoritativeCommitFixtures.Equal(0, placement.RejectedSpinEvidence.Count);

        var analysis = new CommittedTerrainTransitionAnalyzer()
            .AnalyzeDetailed(committed, expectedAxisColumn: axis);
        AuthoritativeCommitFixtures.Equal(SpinRecognitionConsensus.ConfirmedFull,
            analysis.SpinRecognition.Consensus);
        var recognition = analysis.SpinRecognition.Candidates.Single();
        AuthoritativeCommitFixtures.Equal(SpinRecognitionStatus.ConfirmedFull, recognition.Status);
        AuthoritativeCommitFixtures.Equal(SpinEvidenceSource.InputReconciled, recognition.EvidenceSource);
        AuthoritativeCommitFixtures.Equal(TetrioParity.Core.Gameplay.TSpinClassification.Full,
            AuthoritativeCommitFixtures.NotNull(recognition.RuleResult).Classification);
        AuthoritativeCommitFixtures.Equal(2, recognition.RuleResult!.OccupiedFrontCornerCount);
        var terrain = AuthoritativeCommitFixtures.NotNull(analysis.TerrainTransition);
        AuthoritativeCommitFixtures.Equal(3, terrain.Results.Single().ActualClearCount);
        AuthoritativeCommitFixtures.Equal(SpinClearDisplayKind.Triple, terrain.Results.Single().DisplayKind);
        AuthoritativeCommitFixtures.Equal(TransitionScopeStatus.ExactAffine,
            terrain.Results.Single().ScopeStatus);
    }

}
