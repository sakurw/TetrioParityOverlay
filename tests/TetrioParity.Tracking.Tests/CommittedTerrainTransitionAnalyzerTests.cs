using TetrioParity.Core.Domain;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Engine.Models;
using CoreGridPoint = TetrioParity.Core.ParityTracking.GridPoint;

namespace TetrioParity.Tracking;

internal static class CommittedTerrainTransitionAnalyzerTests
{
    public static void RunAll()
    {
        TssTsdAndTstUseTheSameAnalyzeEntry();
        EveryCandidateIsAnalyzedInBothPasses();
        NonTAndMixedBatchesAreIneligible();
        IneligibleCommitKindsAndEmptyCandidateListsReturnNull();
        BoundaryMismatchesReturnUnknownWithEveryProbe();
        UnsafeProbeReturnsUnknownWithoutSelectingAnotherCandidate();
        LegacySingletonIsIgnored();
        ConsensusIsIndependentOfCandidateOrder();
        TelemetryOwnsItsCollections();
    }

    private static void TssTsdAndTstUseTheSameAnalyzeEntry()
    {
        var analyzer = new CommittedTerrainTransitionAnalyzer();
        foreach (var clearCount in new[] { 1, 2, 3 })
        {
            var fixture = CreateFixture(clearCount);
            var telemetry = NotNull(analyzer.Analyze(Commit(fixture.Transition)));

            Equal(new ParityFrame(fixture.Axis, fixture.ReferenceRow),
                telemetry.CanonicalFrame);
            Equal(1, telemetry.PlacementTransitions.Count);
            Equal(1, telemetry.Results.Count);
            Equal(TransitionScopeStatus.ExactAffine, telemetry.Results[0].ScopeStatus);
            Equal(clearCount, telemetry.Results[0].ActualClearCount);
            Equal((SpinClearDisplayKind)clearCount, telemetry.Results[0].DisplayKind);
            Equal(TransitionConsensusStatus.Confirmed, telemetry.Consensus.Status);
        }
    }

    private static void EveryCandidateIsAnalyzedInBothPasses()
    {
        var fixture = CreateFixture(1);
        LockedPlacementTransition[] placements =
        [
            fixture.Transition,
            Copy(fixture.Transition),
        ];
        var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
        var reducer = new RecordingReducer(new PlacementCandidateConsensusReducer());
        var telemetry = NotNull(new CommittedTerrainTransitionAnalyzer(engine, reducer)
            .Analyze(Commit(placements)));

        Equal(4, engine.Requests.Count);
        True(engine.Requests.Take(2).All(request => request.TargetFrames.Count == 0));
        True(engine.Requests.Skip(2).All(request =>
            request.TargetFrames.SequenceEqual(new[] { fixture.Frame })));
        Same(placements[0], engine.Requests[0].Placement);
        Same(placements[1], engine.Requests[1].Placement);
        Same(placements[0], engine.Requests[2].Placement);
        Same(placements[1], engine.Requests[3].Placement);
        Equal(1, reducer.Calls);
        Equal(2, reducer.LastResults!.Count);
        Equal(2, telemetry.Results.Count);
    }

    private static void NonTAndMixedBatchesAreIneligible()
    {
        var fixture = CreateFixture(1);
        var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
        var analyzer = new CommittedTerrainTransitionAnalyzer(engine);
        var nonT = WithPiece(fixture.Transition, CellKind.I);

        Null(analyzer.Analyze(Commit(nonT)));
        Null(analyzer.Analyze(Commit(fixture.Transition, nonT)));
        Equal(0, engine.Requests.Count);
    }

    private static void IneligibleCommitKindsAndEmptyCandidateListsReturnNull()
    {
        var fixture = CreateFixture(1);
        var analyzer = new CommittedTerrainTransitionAnalyzer();
        foreach (var outcome in new[]
        {
            BoardCommitOutcome.InitialSeed,
            BoardCommitOutcome.HistoryLost,
            BoardCommitOutcome.NoChange,
            BoardCommitOutcome.AwaitingPostLockPixels,
        })
        {
            Null(analyzer.Analyze(Commit([fixture.Transition], outcome: outcome)));
        }

        Null(analyzer.Analyze(Commit(
            Array.Empty<LockedPlacementTransition>(),
            board: fixture.Transition.AfterBoard)));
        Null(analyzer.Analyze(Commit(
            [fixture.Transition],
            isCommitted: false)));
        Null(analyzer.Analyze(new BoardCommitResult(
            BoardCommitOutcome.ConfirmedPrediction,
            true,
            null,
            fixture.Transition.ClearedRows,
            1,
            "missing board")
        {
            PlacementTransitions = [fixture.Transition],
        }));
    }

    private static void BoundaryMismatchesReturnUnknownWithEveryProbe()
    {
        var fixture = CreateFixture(1);
        var baseTransition = fixture.Transition;
        var mismatches = new[]
        {
            Commit(
                [baseTransition],
                board: baseTransition.AfterBoard.WithCell(0, 20, CellKind.Garbage)),
            Commit(
                [baseTransition],
                clearedRows: [fixture.ReferenceRow + 1]),
            Commit(
                [baseTransition, new LockedPlacementTransition(
                    baseTransition.BeforeBoard.WithCell(0, 20, CellKind.Garbage),
                    baseTransition.AfterBoard,
                    CellKind.T,
                    baseTransition.PlacedCells,
                    baseTransition.ClearedRows)]),
        };

        foreach (var commit in mismatches)
        {
            var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
            var reducer = new RecordingReducer(new PlacementCandidateConsensusReducer());
            var telemetry = NotNull(
                new CommittedTerrainTransitionAnalyzer(engine, reducer).Analyze(commit));

            Equal(commit.PlacementTransitions.Count, engine.Requests.Count);
            True(engine.Requests.All(request => request.TargetFrames.Count == 0));
            Equal(commit.PlacementTransitions.Count, telemetry.PlacementTransitions.Count);
            Equal(commit.PlacementTransitions.Count, telemetry.Results.Count);
            Equal(TransitionConsensusStatus.Unknown, telemetry.Consensus.Status);
            Null(telemetry.CanonicalFrame);
            Equal(0, reducer.Calls);
        }
    }

    private static void UnsafeProbeReturnsUnknownWithoutSelectingAnotherCandidate()
    {
        var fixture = CreateFixture(1);
        var valid = fixture.Transition;
        var invalid = new LockedPlacementTransition(
            valid.BeforeBoard,
            valid.AfterBoard,
            CellKind.T,
            [new CoreGridPoint(0, 30), new(1, 30), new(2, 30), new(3, 30)],
            valid.ClearedRows);
        var engine = new RecordingEngine(new UnifiedTerrainTransitionEngine());
        var reducer = new RecordingReducer(new PlacementCandidateConsensusReducer());
        var telemetry = NotNull(new CommittedTerrainTransitionAnalyzer(engine, reducer)
            .Analyze(Commit(valid, invalid)));

        Equal(2, engine.Requests.Count);
        Equal(2, telemetry.Results.Count);
        Equal(TransitionScopeStatus.ExactAffine, telemetry.Results[0].ScopeStatus);
        Equal(TransitionScopeStatus.Invalid, telemetry.Results[1].ScopeStatus);
        Equal(TransitionConsensusStatus.Unknown, telemetry.Consensus.Status);
        Null(telemetry.CanonicalFrame);
        Equal(0, reducer.Calls);
    }

    private static void LegacySingletonIsIgnored()
    {
        var fixture = CreateFixture(1);
        var legacyOnly = new BoardCommitResult(
            BoardCommitOutcome.ConfirmedPrediction,
            true,
            fixture.Transition.AfterBoard,
            fixture.Transition.ClearedRows,
            1,
            "legacy",
            fixture.Transition);

        Null(new CommittedTerrainTransitionAnalyzer().Analyze(legacyOnly));
    }

    private static void ConsensusIsIndependentOfCandidateOrder()
    {
        var fixture = CreateFixture(2);
        var first = fixture.Transition;
        var second = Copy(first);
        var analyzer = new CommittedTerrainTransitionAnalyzer();

        var forward = NotNull(analyzer.Analyze(Commit(first, second)));
        var reverse = NotNull(analyzer.Analyze(Commit(second, first)));

        Equal(forward.Consensus.Status, reverse.Consensus.Status);
        Equal(forward.Consensus.ConfirmedRawState, reverse.Consensus.ConfirmedRawState);
        Equal(forward.Consensus.ConfirmedProjectedState,
            reverse.Consensus.ConfirmedProjectedState);
        Equal(forward.Consensus.ConfirmedGroup, reverse.Consensus.ConfirmedGroup);
        Equal(forward.CanonicalFrame, reverse.CanonicalFrame);
    }

    private static void TelemetryOwnsItsCollections()
    {
        var fixture = CreateFixture(1);
        var placements = new List<LockedPlacementTransition> { fixture.Transition };
        var result = new UnifiedTerrainTransitionEngine().Analyze(
            new TerrainTransitionRequest(fixture.Transition, [fixture.Frame]));
        var results = new List<TerrainTransitionResult> { result };
        var telemetry = new TerrainTransitionTelemetry(
            placements,
            results,
            new PlacementCandidateConsensusReducer().Reduce(results),
            fixture.Frame);

        placements.Clear();
        results.Clear();
        Equal(1, telemetry.PlacementTransitions.Count);
        Equal(1, telemetry.Results.Count);

        Throws<ArgumentException>(() => new TerrainTransitionTelemetry(
            [fixture.Transition],
            Array.Empty<TerrainTransitionResult>(),
            telemetry.Consensus,
            fixture.Frame));
        Throws<ArgumentException>(() => new TerrainTransitionTelemetry(
            [null!],
            [result],
            telemetry.Consensus,
            fixture.Frame));
        Throws<ArgumentException>(() => new TerrainTransitionTelemetry(
            [fixture.Transition],
            [null!],
            telemetry.Consensus,
            fixture.Frame));
    }

    private static TransitionFixture CreateFixture(int clearCount)
    {
        const int axis = 4;
        const int referenceRow = 4;
        var before = new BoardSnapshot();
        for (var y = 0; y < referenceRow; y++)
        {
            before = FillAllExcept(before, y, axis);
        }

        CoreGridPoint[] placedCells;
        switch (clearCount)
        {
            case 1:
                placedCells =
                [
                    new(4, referenceRow),
                    new(5, referenceRow),
                    new(6, referenceRow),
                    new(5, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, 4, 5, 6);
                break;
            case 2:
                placedCells =
                [
                    new(5, referenceRow),
                    new(5, referenceRow + 1),
                    new(5, referenceRow + 2),
                    new(6, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, 5);
                before = FillAllExcept(before, referenceRow + 1, 5, 6);
                break;
            case 3:
                placedCells =
                [
                    new(axis, referenceRow),
                    new(axis, referenceRow + 1),
                    new(axis, referenceRow + 2),
                    new(axis + 1, referenceRow + 1),
                ];
                before = FillAllExcept(before, referenceRow, axis);
                before = FillAllExcept(before, referenceRow + 1, axis, axis + 1);
                before = FillAllExcept(before, referenceRow + 2, axis);
                break;
            default:
                throw new ArgumentOutOfRangeException(nameof(clearCount));
        }

        var simulation = new LockedPlacementSimulator().Simulate(
            before,
            CellKind.T,
            placedCells);
        True(simulation.IsValid);
        var after = NotNull(simulation.AfterBoard);
        var clearedRows = Enumerable.Range(referenceRow, clearCount).ToArray();
        SequenceEqual(clearedRows, simulation.ClearedRows);
        return new TransitionFixture(
            new LockedPlacementTransition(
                before,
                after,
                CellKind.T,
                placedCells,
                clearedRows),
            new ParityFrame(axis, referenceRow));
    }

    private static BoardSnapshot FillAllExcept(
        BoardSnapshot source,
        int row,
        params int[] emptyColumns)
    {
        var result = source;
        var empty = emptyColumns.ToHashSet();
        for (var x = 0; x < result.Width; x++)
        {
            if (!empty.Contains(x))
            {
                result = result.WithCell(x, row, CellKind.Garbage);
            }
        }

        return result;
    }

    private static BoardCommitResult Commit(
        params LockedPlacementTransition[] placements) => Commit(
            placements,
            board: placements.FirstOrDefault()?.AfterBoard);

    private static BoardCommitResult Commit(
        IReadOnlyList<LockedPlacementTransition> placements,
        BoardCommitOutcome outcome = BoardCommitOutcome.AcceptedLegalRecovery,
        bool isCommitted = true,
        BoardSnapshot? board = null,
        IReadOnlyList<int>? clearedRows = null)
    {
        board ??= placements.FirstOrDefault()?.AfterBoard;
        clearedRows ??= placements.FirstOrDefault()?.ClearedRows ?? Array.Empty<int>();
        return new BoardCommitResult(
            outcome,
            isCommitted,
            board,
            clearedRows,
            1,
            "test")
        {
            PlacementTransitions = placements,
        };
    }

    private static LockedPlacementTransition Copy(LockedPlacementTransition source) =>
        new(
            source.BeforeBoard,
            source.AfterBoard,
            source.Piece,
            source.PlacedCells,
            source.ClearedRows,
            source.SpinEvidence);

    private static LockedPlacementTransition WithPiece(
        LockedPlacementTransition source,
        CellKind piece) =>
        new(
            source.BeforeBoard,
            source.AfterBoard,
            piece,
            source.PlacedCells,
            source.ClearedRows,
            source.SpinEvidence);

    private sealed class RecordingEngine(IUnifiedTerrainTransitionEngine inner)
        : IUnifiedTerrainTransitionEngine
    {
        public List<TerrainTransitionRequest> Requests { get; } = [];

        public TerrainTransitionResult Analyze(TerrainTransitionRequest request)
        {
            Requests.Add(request);
            return inner.Analyze(request);
        }
    }

    private sealed class RecordingReducer(IPlacementCandidateConsensusReducer inner)
        : IPlacementCandidateConsensusReducer
    {
        public int Calls { get; private set; }

        public IReadOnlyList<TerrainTransitionResult>? LastResults { get; private set; }

        public TransitionConsensus Reduce(IReadOnlyList<TerrainTransitionResult> results)
        {
            Calls++;
            LastResults = results;
            return inner.Reduce(results);
        }
    }

    private sealed record TransitionFixture(
        LockedPlacementTransition Transition,
        ParityFrame Frame)
    {
        public int Axis => Frame.AxisColumn;

        public int ReferenceRow => Frame.ReferenceRow;
    }

    private static void True(bool value)
    {
        if (!value)
        {
            throw new InvalidOperationException("Expected true.");
        }
    }

    private static void Null(object? value)
    {
        if (value is not null)
        {
            throw new InvalidOperationException($"Expected null; actual {value}.");
        }
    }

    private static T NotNull<T>(T? value)
        where T : class => value ?? throw new InvalidOperationException("Expected non-null.");

    private static void Same(object expected, object actual)
    {
        if (!ReferenceEquals(expected, actual))
        {
            throw new InvalidOperationException("Expected the same instance.");
        }
    }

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
