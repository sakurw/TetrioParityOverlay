using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using TetrioParity.Tracking;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

internal static class AuthoritativeCommitFixtures
{
    internal static (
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

    internal static VisualTssFixture CreateTssFixture()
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

    internal static AuthoritativeBoardCommitGate SeedVisualGate(BoardSnapshot before)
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

    internal static BoardPlacementCandidate Candidate(
        VisualTssFixture fixture,
        CellKind piece) =>
        new(
            fixture.Before,
            fixture.After,
            piece,
            fixture.PlacedCells,
            fixture.ClearedRows);

    internal static BoardSnapshot FillAllExcept(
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

    internal static AuthoritativeBoardCommitGate SeedGate(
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

    internal static PendingBoardCommit Begin(
        AuthoritativeBoardCommitGate gate,
        TrackingUpdate prediction) =>
        NotNull(gate.BeginLock(NotNull(prediction.Snapshot.LastInput), prediction));
    internal static DeterministicBoardTracker Synchronized(CellKind active)
    {
        var tracker = new DeterministicBoardTracker();
        tracker.ApplyNext(Next([active, CellKind.J, CellKind.L, CellKind.O, CellKind.S], 1));
        tracker.ApplyNext(Next([CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.Z], 2));
        tracker.SeedBoard(new BoardSnapshot(), 3);
        return tracker;
    }

    internal static BoardObservation Observed(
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

    internal static BoardSnapshot HorizontalI(int startX)
    {
        var board = new BoardSnapshot();
        for (var x = startX; x < startX + 4; x++)
        {
            board = board.WithCell(x, 0, CellKind.I);
        }

        return board;
    }

    internal static BoardSnapshot GarbageRow(int holeColumn)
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

    internal static BoardSnapshot AddO(BoardSnapshot board, int startX) =>
        AddO(board, startX, startY: 0);

    internal static BoardSnapshot AddO(BoardSnapshot board, int startX, int startY) =>
        board
            .WithCell(startX, startY, CellKind.O)
            .WithCell(startX + 1, startY, CellKind.O)
            .WithCell(startX, startY + 1, CellKind.O)
            .WithCell(startX + 1, startY + 1, CellKind.O);

    internal static NextObservation Next(IReadOnlyList<CellKind> queue, long ticks) =>
        new(queue, 1.0, ticks, "commit-gate-test");

    internal static InputSignal Down(GameAction action, long ticks) =>
        new(action, KeyTransition.Down, ticks);

    internal static int OccupiedCount(BoardSnapshot board)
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

    internal static void Same(BoardSnapshot expected, BoardSnapshot actual)
    {
        for (var y = 0; y < expected.Height; y++)
        {
            for (var x = 0; x < expected.Width; x++)
            {
                Equal(expected[x, y], actual[x, y]);
            }
        }
    }

    internal static T NotNull<T>(T? value)
        where T : class => value ?? throw new InvalidOperationException("Expected non-null value.");

    internal static void True(bool condition)
    {
        if (!condition)
        {
            throw new InvalidOperationException("Expected true.");
        }
    }

    internal static void False(bool condition) => True(!condition);

    internal static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    internal static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException(
                $"Expected [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    internal static void SetEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.ToHashSet().SetEquals(actual))
        {
            throw new InvalidOperationException(
                $"Expected set [{string.Join(',', expected)}]; actual [{string.Join(',', actual)}].");
        }
    }

    internal static PtVector ToRaw(ParityAnalysis analysis) =>
        new(analysis.EvenWidthSide.Difference, analysis.OddWidthSide.Difference);

    internal static IReadOnlyList<CoreGridPoint> ToCorePoints(
        IReadOnlyList<TetrioParity.Tracking.GridPoint> points) =>
        points.Select(point => new CoreGridPoint(point.X, point.Y)).ToArray();

    internal sealed record VisualTssFixture(
        BoardSnapshot Before,
        BoardSnapshot After,
        CoreGridPoint[] PlacedCells,
        int[] ClearedRows,
        int Axis,
        int ReferenceRow);

    internal sealed class ReplayEvidenceProvider(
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

    internal sealed class CountingKickProvider(string profileId)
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

    internal static void Throws<TException>(Action action)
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
