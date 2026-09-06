using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Evaluation;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Models;
using TetrioParity.Search.Reachability;

internal static class Phase3Tests
{
    public static void Register(Action<string, Action> run)
    {
        run("reachability exhausts every empty-board grounded T pose", ExhaustiveEmptyBoard);
        run("practical search order preserves every pose and final-rotation route", PracticalTraversalPreservesReachability);
        run("reachability retains deterministic final-rotation edges", RotationEdgesAreDeterministic);
        run("reachability uses occupied support outside the construction envelope", OutsideEnvelopeSupportAffectsReachability);
        run("same-T search finds a reachable line-clear spin", FindsReachableTSpin);
        run("same-T search rejects a pose without a final rotation edge", RejectsNonRotation);
        run("same-T search excludes T-Spin Zero from terminal results", ExcludesZeroClear);
        run("same-T search routes every accepted pose through unified parity", UsesUnifiedParity);
        run("clear scheduling counts equal the actual line-collapse simulator", SchedulingClearCounts);
    }

    private static void PracticalTraversalPreservesReachability()
    {
        var core = new ReachableLockEnumerator().Enumerate(new BoardSnapshot(), CellKind.T, MovementRuleProfile.TetrioSrsPlus);
        var search = new SearchBoardReachableLockEnumerator().Enumerate(SearchBoard.Empty, CellKind.T, MovementRuleProfile.TetrioSrsPlus);
        SetEqual(ReachabilitySignatures(core).ToHashSet(), ReachabilitySignatures(search).ToHashSet());
        Equal(RotationState.Reverse, search.Locks[0].Pose.Rotation);
        Equal(RotationState.Spawn, search.Locks[^1].Pose.Rotation);
        var priorities = search.Locks.Select(item => PracticalRotationOrder.Priority(item.Pose.Rotation)).ToArray();
        SequenceEqual(priorities.Order(), priorities);
    }

    private static void ExhaustiveEmptyBoard()
    {
        var result = new SearchBoardReachableLockEnumerator().Enumerate(
            SearchBoard.Empty,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus);
        var actual = result.Locks
            .Select(static item => PoseKey(item.Pose))
            .ToHashSet();
        var expected = EnumerateStaticGroundedTPoses(SearchBoard.Empty).ToHashSet();

        SetEqual(expected, actual);
        Equal(34, actual.Count);
        True(result.ReachableStateCount > result.Locks.Count);
        True(result.Locks.Any(static item => item.CanEndWithRotation));
    }

    private static void RotationEdgesAreDeterministic()
    {
        var enumerator = new SearchBoardReachableLockEnumerator();
        var first = enumerator.Enumerate(
            SearchBoard.Empty,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus);
        var second = enumerator.Enumerate(
            SearchBoard.Empty,
            CellKind.T,
            MovementRuleProfile.TetrioSrsPlus);

        SequenceEqual(ReachabilitySignatures(first), ReachabilitySignatures(second));
        foreach (var item in first.Locks)
        {
            foreach (var edge in item.RotationEndEdges)
            {
                Equal(PoseKey(item.Pose), PoseKey(edge.To));
                Equal(edge.From.Rotation, edge.KickEvidence.From);
                Equal(edge.To.Rotation, edge.KickEvidence.To);
                Equal(
                    edge.From.OriginX + edge.KickEvidence.Offset.X,
                    edge.To.OriginX);
                Equal(
                    edge.From.OriginY + edge.KickEvidence.Offset.Y,
                    edge.To.OriginY);
            }
        }
    }

    private static void OutsideEnvelopeSupportAffectsReachability()
    {
        var envelope = new AutoConstructionEnvelope(
            MinX: 0,
            MaxXExclusive: SearchBitboard.Width,
            MinY: 1,
            MaxYExclusive: 3);
        var target = TetrominoGeometry.CreatePose(
            CellKind.O,
            RotationState.Spawn,
            originX: TetrominoGeometry.SpawnX,
            originY: 0);
        var support = new GameplayGridPoint(4, 0);

        True(target.Cells.All(cell => envelope.Contains(cell.X, cell.Y)));
        True(!envelope.Contains(support.X, support.Y));

        var enumerator = new SearchBoardReachableLockEnumerator();
        var withoutSupport = enumerator.Enumerate(
            SearchBoard.Empty,
            CellKind.O,
            MovementRuleProfile.TetrioSrsPlus);
        var withSupportBoard = SearchBoard.Empty.WithCell(support.X, support.Y);
        var withSupport = enumerator.Enumerate(
            withSupportBoard,
            CellKind.O,
            MovementRuleProfile.TetrioSrsPlus);
        var targetKey = PoseKey(target);

        True(!withoutSupport.Locks.Any(item => PoseKey(item.Pose) == targetKey));
        True(withSupport.Locks.Any(item => PoseKey(item.Pose) == targetKey));
        True(withSupportBoard.IsOccupied(support.X, support.Y));
    }

    private static void FindsReachableTSpin()
    {
        var fixture = CreateSingleFixture();
        var result = new SameCurrentTSpinSearch().Search(
            SearchBoard.FromBoardSnapshot(fixture.Board),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins,
            [new ParityFrame(4, 0)]);
        var candidate = result.Candidates.SingleOrDefault(item =>
            item.Pose.Cells.Select(static cell => (GridPoint)cell).ToHashSet()
                .SetEquals(fixture.Cells));

        NotNull(candidate);
        Equal(1, candidate!.ActualClearCount);
        Equal(TSpinClassification.Mini, candidate.BestClassification);
        True(candidate.Routes.All(static route => route.SpinRuleResult.IsSpin));
        Equal(1, candidate.ParityTransition.ActualClearCount);
        True(result.IsComplete);
    }

    private static void RejectsNonRotation()
    {
        var fixture = CreateSingleFixture();
        var pose = ResolvePose(fixture.Cells);
        var reachability = new FixedReachability(new ReachableLockPose(pose, []));
        var engine = new RecordingTransitionEngine();
        var result = new SameCurrentTSpinSearch(
            reachability,
            transitionEngine: engine).Search(
                SearchBoard.FromBoardSnapshot(fixture.Board),
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Candidates.Count);
        Equal(0, result.RotationEndedPoseCount);
        Equal(new TSpinStageCounters(1, 0, 0, 0, 0), result.StageCounters!);
        Equal(0, engine.Requests.Count);
    }

    private static void ExcludesZeroClear()
    {
        var board = new BoardSnapshot()
            .WithCell(4, 0, CellKind.Garbage)
            .WithCell(4, 2, CellKind.Garbage)
            .WithCell(6, 2, CellKind.Garbage);
        var pose = TetrominoGeometry.CreatePose(
            CellKind.T,
            RotationState.Spawn,
            originX: 4,
            originY: 0);
        var reachability = new FixedReachability(new ReachableLockPose(
            pose,
            [CreateDirectRotationEdge(pose, RotationState.Right)]));
        var engine = new RecordingTransitionEngine();
        var result = new SameCurrentTSpinSearch(
            reachability,
            transitionEngine: engine).Search(
                SearchBoard.FromBoardSnapshot(board),
                MovementRuleProfile.TetrioSrsPlus,
                SpinRuleProfile.TetrioTSpins);

        Equal(0, result.Candidates.Count);
        Equal(1, result.RotationEndedPoseCount);
        Equal(new TSpinStageCounters(1, 1, 1, 0, 0), result.StageCounters!);
        Equal(0, result.ClearStageCounters.Single().ClearCount);
        Equal(0, engine.Requests.Count);
        var rule = new TSpinRuleEvaluator().Evaluate(new TSpinEvaluationRequest(
            board,
            pose,
            lastSuccessfulActionWasRotation: true,
            SpinRuleProfile.TetrioTSpins,
            CreateDirectRotationEdge(pose, RotationState.Right).KickEvidence));
        True(rule.IsSpin);
    }

    private static void SchedulingClearCounts()
    {
        var simulator = new LockedPlacementSimulator();
        var board = CreateSingleFixture().Board;
        foreach (var shift in new[] { 0, 1, 5 })
        {
            var shifted = new BoardSnapshot();
            for (var y = 0; y < board.Height - shift; y++)
            for (var x = 0; x < board.Width; x++)
                if (board.IsOccupied(x, y)) shifted = shifted.WithCell(x, y + shift, CellKind.Garbage);
            var searchBoard = SearchBoard.FromBoardSnapshot(shifted);
            var locks = new SearchBoardReachableLockEnumerator().Enumerate(searchBoard, CellKind.T, MovementRuleProfile.TetrioSrsPlus);
            foreach (var item in locks.Locks)
            {
                var simulation = simulator.Simulate(shifted, CellKind.T, item.Pose.Cells.Select(cell => (GridPoint)cell).ToArray());
                True(simulation.IsValid);
                Equal(simulation.ClearedRows.Count, TSpinExplorationOrder.CountCompletedRows(searchBoard, item.Pose));
            }
        }
    }

    private static void UsesUnifiedParity()
    {
        var fixture = CreateSingleFixture();
        var engine = new RecordingTransitionEngine();
        var search = new SameCurrentTSpinSearch(transitionEngine: engine);
        var first = search.Search(
            SearchBoard.FromBoardSnapshot(fixture.Board),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);
        var second = search.Search(
            SearchBoard.FromBoardSnapshot(fixture.Board),
            MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioTSpins);

        True(first.Candidates.Count > 0);
        Equal(first.Candidates.Count + second.Candidates.Count, engine.Requests.Count);
        SequenceEqual(CandidateSignatures(first), CandidateSignatures(second));
        True(first.Candidates.All(candidate =>
            candidate.ParityTransition.ActualClearCount == candidate.ActualClearCount));
    }

    private static IEnumerable<string> EnumerateStaticGroundedTPoses(SearchBoard board)
    {
        foreach (var rotation in Enum.GetValues<RotationState>())
        {
            for (var originY = -3; originY < SearchBitboard.Height; originY++)
            {
                for (var originX = -3; originX < SearchBitboard.Width + 3; originX++)
                {
                    var cells = TetrominoGeometry.GetAbsoluteCells(
                        CellKind.T,
                        rotation,
                        originX,
                        originY);
                    if (!IsLegal(board, cells))
                    {
                        continue;
                    }

                    var below = cells.Select(static cell =>
                        new GameplayGridPoint(cell.X, cell.Y - 1));
                    if (!IsLegal(board, below))
                    {
                        yield return $"{rotation}:{originX}:{originY}";
                    }
                }
            }
        }
    }

    private static bool IsLegal(SearchBoard board, IEnumerable<GameplayGridPoint> cells) =>
        cells.All(cell =>
            (uint)cell.X < SearchBitboard.Width &&
            (uint)cell.Y < SearchBitboard.Height &&
            !board.IsOccupied(cell.X, cell.Y));

    private static IEnumerable<string> ReachabilitySignatures(ReachabilityEnumeration result) =>
        result.Locks.Select(item => $"{PoseKey(item.Pose)}=" + string.Join(
            ',',
            item.RotationEndEdges.Select(edge =>
                $"{edge.Kind}:{edge.From}:{edge.KickEvidence.OverallAttemptIndex}")));

    private static IEnumerable<string> CandidateSignatures(SameCurrentTSpinSearchResult result) =>
        result.Candidates.Select(candidate =>
            $"{PoseKey(candidate.Pose)}:{candidate.ActualClearCount}:{candidate.BestClassification}");

    private static string PoseKey(PlacementPoseEvidence pose) =>
        $"{pose.Rotation}:{pose.OriginX}:{pose.OriginY}";

    private static string PoseKey(ReachabilityPose pose) =>
        $"{pose.Rotation}:{pose.OriginX}:{pose.OriginY}";

    private static RotationEndEdge CreateDirectRotationEdge(
        PlacementPoseEvidence pose,
        RotationState from)
    {
        var target = new ReachabilityPose(pose.Rotation, pose.OriginX, pose.OriginY);
        var source = new ReachabilityPose(from, pose.OriginX, pose.OriginY);
        var evidence = new RotationKickEvidence(
            MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId,
            new RotationTransition(from, pose.Rotation),
            new RotationKickAttempt(KickOffset.Zero, 0, null));
        return new RotationEndEdge(
            source,
            target,
            ReachabilityEdgeKind.RotateCounterClockwise,
            evidence);
    }

    private static PlacementPoseEvidence ResolvePose(IReadOnlyCollection<GridPoint> cells)
    {
        if (!TetrominoGeometry.TryResolveTPose(
                cells,
                EvidenceConfidence.GeometryDerived,
                out var pose) || pose is null)
        {
            throw new InvalidOperationException("Fixture T pose was not resolved.");
        }

        return pose;
    }

    private static TSpinFixture CreateSingleFixture()
    {
        GridPoint[] cells =
        [
            new(4, 0),
            new(5, 0),
            new(6, 0),
            new(5, 1),
        ];
        var before = FillAllExcept(new BoardSnapshot(), 0, 4, 5, 6)
            // Right -> Spawn reaches the final floor pose only after the
            // direct and first shifted tests collide with these cells.
            .WithCell(3, 1, CellKind.Garbage)
            .WithCell(6, 1, CellKind.Garbage);
        return new TSpinFixture(before, cells);
    }

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot source,
        int row,
        params int[] emptyColumns)
    {
        var empty = emptyColumns.ToHashSet();
        var result = source;
        for (var x = 0; x < result.Width; x++)
        {
            if (!empty.Contains(x))
            {
                result = result.WithCell(x, row, CellKind.Garbage);
            }
        }

        return result;
    }

    private static void SetEqual<T>(IReadOnlySet<T> expected, IReadOnlySet<T> actual)
    {
        if (!expected.SetEquals(actual))
        {
            throw new InvalidOperationException(
                $"Set mismatch. Expected {expected.Count}; actual {actual.Count}.");
        }
    }

    private static void SequenceEqual<T>(IEnumerable<T> expected, IEnumerable<T> actual)
    {
        if (!expected.SequenceEqual(actual))
        {
            throw new InvalidOperationException("Sequences differ.");
        }
    }

    private static void Equal<T>(T expected, T actual)
    {
        if (!EqualityComparer<T>.Default.Equals(expected, actual))
        {
            throw new InvalidOperationException($"Expected {expected}; actual {actual}.");
        }
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true; actual false.");
        }
    }

    private static void NotNull(object? value)
    {
        if (value is null)
        {
            throw new InvalidOperationException("Expected a non-null value.");
        }
    }

    private sealed record TSpinFixture(BoardSnapshot Board, IReadOnlyList<GridPoint> Cells);

    private sealed class FixedReachability(ReachableLockPose reachableLock)
        : ISearchReachableLockEnumerator
    {
        public ReachabilityEnumeration Enumerate(
            SearchBoard board,
            CellKind piece,
            MovementRuleProfile movementRules,
            CancellationToken cancellationToken = default) =>
            new(piece, [reachableLock], reachableStateCount: 1);
    }

    private sealed class RecordingTransitionEngine : IUnifiedTerrainTransitionEngine
    {
        private readonly IUnifiedTerrainTransitionEngine _inner =
            new UnifiedTerrainTransitionEngine();

        public List<TerrainTransitionRequest> Requests { get; } = [];

        public TerrainTransitionResult Analyze(TerrainTransitionRequest request)
        {
            Requests.Add(request);
            return _inner.Analyze(request);
        }
    }
}
