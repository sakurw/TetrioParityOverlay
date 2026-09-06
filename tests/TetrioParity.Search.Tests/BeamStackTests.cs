using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class BeamStackTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("beam-stack width postpones every sorted range without deleting late success", Boundaries);
        run("beam-stack discovers independently replayable four through seven piece TSD and seven piece TST", DeepWitnesses);
        run("beam-stack one-step slices and different widths exhaust the same finite goal witnesses", ResumeAndWidths);
        run("beam-stack preserves actual empty and occupied HOLD flow and rejects unavailable HOLD", HoldLineage);
        run("beam-stack rejects unknown CURRENT blocked spawn and intermediate full rows", InvalidRoots);
        run("beam-stack limits cancellation and live enumeration memory remain explicitly provisional", LimitsAndCancellation);
        run("beam-stack interrupted Core BFS preserves the exact resumable beam frontier", InterruptedBfs);
        run("beam-stack session has a separate fair generator slot and cannot certify auxiliary exhaustion", SessionIntegration);
    }

    private static readonly BeamStackOptions TestOptions = new(Width: 1, MaxWorkStates: 5_000_000,
        MaxEstimatedFrontierBytes: 128L * 1024 * 1024);
    private static readonly IReadOnlyList<PatternConstructionSeed> Corpus = ProductionPatternCorpus.Create();

    private static void Boundaries()
    {
        var window = new BeamStackWindow<int>(Enumerable.Range(0, 11).ToArray(), 3);
        var visited = new List<int>();
        do
        {
            Require(window.Items.Count == 11 && window.DeferredCount == 11 - window.End,
                "The width-dropped tail was removed rather than retained.");
            visited.AddRange(window.Items.Skip(window.Start).Take(window.End - window.Start));
        } while (window.AdvanceBand());
        Require(visited.SequenceEqual(Enumerable.Range(0, 11)), "A backtrack lost, repeated or reordered a band.");
        var narrow = new BeamStackWindow<bool>([false, false, false, true], 1);
        var backtracks = 0;
        while (!narrow.Items[narrow.Start] && narrow.AdvanceBand()) backtracks++;
        Require(narrow.Items[narrow.Start] && backtracks == 3 && !narrow.AdvanceBand(),
            "A late successful range became unreachable after earlier failures.");
        Throws<ArgumentOutOfRangeException>(() => new BeamStackOptions(Width: 0).Validate());
    }

    private static void DeepWitnesses()
    {
        foreach (var id in new[] { "tsd-seven/d00/s38/strict", "tsd-seven/d00/s3c/strict",
            "tsd-seven/d00/s3e/strict", "tsd-seven/d00/s3f/strict", "tst-seven/d00/s3f/strict" })
        {
            var fixture = Fixture(id);
            var result = Run(fixture, stopAfterFirst: true);
            Require(result.Paths.Count > 0, $"No beam-stack proof for {id}: {result.Metrics}.");
            Require(result.Paths.All(path => path.Construction.ActualTotalPieceCount == fixture.Plan.TotalPieceCount &&
                path.Construction.ActualClearCount == fixture.Goal.TargetClearRows.Count &&
                path.Provenance.GeneratorKind == CandidateGeneratorKind.BeamStack && path.Provenance.IsHeuristic),
                "A beam leaf bypassed full proof or lost provisional provenance.");
            TwoPieceExactOracle.VerifyAll(fixture.Request, result.Paths, fixture.Plan.TotalPieceCount);
            Require(result.Metrics.Partitions.All(item => item.Key.TotalPieceCount == fixture.Plan.TotalPieceCount &&
                item.Key.TargetClearCount == fixture.Goal.TargetClearRows.Count &&
                item.Key.TerminalOrientation == fixture.Goal.TerminalT.Rotation &&
                item.Key.PivotBand == fixture.Goal.TerminalT.OriginY / 4), "The beam partition identity is incomplete.");
            Console.WriteLine($"INFO beam-stack {id}: paths={result.Paths.Count}, states={result.Metrics.States}, " +
                $"deferred={result.Metrics.DeferredNodes}, backtracks={result.Metrics.Backtracks}, ordered={result.Metrics.OrderedCalls}");
        }
    }

    private static void ResumeAndWidths()
    {
        var fixture = Fixture("tsd-seven/d00/s3c/strict");
        var oneStep = Run(fixture, quantum: 1);
        var batched = Run(fixture, quantum: 10_000);
        var wider = Run(fixture, TestOptions with { Width = 4 }, quantum: 10_000);
        Require(oneStep.Metrics.Status == "FiniteAuxiliaryWorkExhausted" &&
            batched.Metrics.Status == oneStep.Metrics.Status && wider.Metrics.Status == oneStep.Metrics.Status,
            $"The finite comparison was cut short: {oneStep.Metrics.Status}/{batched.Metrics.Status}/{wider.Metrics.Status}.");
        var keys = oneStep.Paths.Select(path => path.GameplayPathKey).Order().ToArray();
        Require(keys.Length > 0 && keys.SequenceEqual(batched.Paths.Select(path => path.GameplayPathKey).Order()) &&
            keys.SequenceEqual(wider.Paths.Select(path => path.GameplayPathKey).Order()),
            "A slice or beam width permanently lost a full-root verified path.");
        Require(oneStep.Metrics.States == batched.Metrics.States && oneStep.Metrics.OrderedCalls == batched.Metrics.OrderedCalls &&
            oneStep.Metrics.Backtracks == batched.Metrics.Backtracks && oneStep.Metrics.DeferredNodes == batched.Metrics.DeferredNodes,
            "Slice boundaries changed deterministic beam work counters.");
        Require(oneStep.Metrics.Backtracks > 0 && oneStep.Metrics.DeferredNodes > 0,
            "The real goal fixture never exercised a deferred beam boundary.");
        TwoPieceExactOracle.VerifyAll(fixture.Request, oneStep.Paths, 5);
    }

    private static void HoldLineage()
    {
        foreach (var action in new[] { PieceFlowHoldAction.StoreCurrentAndTakeNext, PieceFlowHoldAction.SwapKnownPiece })
        {
            var fixture = Fixture("tsd-seven/d00/s38/strict", action);
            var result = Run(fixture, stopAfterFirst: true);
            Require(result.Paths.Count > 0 && result.Paths.All(path => path.Construction.Steps[0].HoldAction == action),
                "Beam-stack lost the real first-turn HOLD action.");
            TwoPieceExactOracle.VerifyAll(fixture.Request, result.Paths, 4);
            var blocked = fixture with { Request = Request(fixture.Seed, new(fixture.Request.PieceFlow.CurrentPiece,
                fixture.Request.PieceFlow.NextQueue, fixture.Request.PieceFlow.HoldKnowledge,
                fixture.Request.PieceFlow.HeldPiece, holdAvailable: false)) };
            var rejected = Run(blocked);
            Require(rejected.Paths.Count == 0 && rejected.Metrics.PieceFlowRejects > 0,
                "A disabled HOLD was used by the ordered beam trace.");
        }
    }

    private static void InvalidRoots()
    {
        var fixture = Fixture("tsd-seven/d00/s38/strict");
        var unknown = fixture with { Request = Request(fixture.Seed, new(null, [CellKind.T], HoldKnowledge.Unknown)) };
        Require(Run(unknown).Metrics.Status == "UnknownCurrent", "Beam-stack invented an unknown CURRENT.");
        var spawn = TetrominoGeometry.GetAbsoluteCells(fixture.Plan.Turns[0].Piece, RotationState.Spawn,
            TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY)[0];
        var blocked = fixture with { Request = Request(fixture.Seed, board: fixture.Seed.Board.WithCell(spawn.X, spawn.Y)) };
        Require(Run(blocked).Paths.Count == 0, "Beam-stack ignored a blocked actual Core spawn.");
        var full = fixture.Seed.Board;
        for (var x = 0; x < 10; x++) full = full.WithCell(x, 10);
        var mid = Run(fixture with { Request = Request(fixture.Seed, board: full) });
        Require(mid.Paths.Count == 0 && mid.Metrics.IntermediateClearRejects > 0,
            "An already full row escaped the no-intermediate-clear boundary.");
    }

    private static void LimitsAndCancellation()
    {
        var fixture = Fixture("tsd-seven/d00/s38/strict");
        foreach (var options in new[] { TestOptions with { MaxWorkStates = 1 }, TestOptions with { MaxEstimatedFrontierBytes = 1 } })
        {
            var result = Run(fixture, options);
            Require(result.Metrics.IsExhausted && result.Metrics.IsProvisional &&
                result.Metrics.Status is "WorkLimit" or "FrontierMemoryLimit", "An operational stop certified a goal scope.");
        }
        using var work = Work(fixture);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Throws<OperationCanceledException>(() => work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1),
            new(), new HashSet<string>(), _ => { }, cancelled.Token));
        Require(work.States == 0 && !work.IsExhausted, "Pre-cancellation consumed hidden work.");
        var cache = new SearchReachabilityCache(0L);
        using var cursor = new OrderedBeamStackCursor(fixture.Request, fixture.Goal, cache, 1);
        var before = cursor.EstimatedMemoryBytes;
        cursor.Step(CancellationToken.None);
        Require(cursor.States > 1 && cursor.EstimatedMemoryBytes > before && cache.EstimatedRetainedBytes == 0,
            "Live BFS payload or scalar Core work was hidden after cache eviction.");
        var states = cursor.States;
        Throws<OperationCanceledException>(() => cursor.Step(cancelled.Token));
        Require(cursor.States == states && !cursor.IsComplete, "A cancelled beam frame lost its resume boundary.");
        cursor.Step(CancellationToken.None);
        Require(cursor.States > states, "A previously cancelled beam frame did not resume.");
    }

    private static void SessionIntegration()
    {
        var fixture = Fixture("tsd-seven/d00/s38/strict");
        var options = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        {
            EnableBeamStack = true, BeamOptions = new(MaxWorkStates: 20),
            CumulativeCpuLimit = TimeSpan.FromSeconds(30), CumulativeStateLimit = 2_000_000,
            CumulativeOrderedLimit = 100_000,
        };
        using var session = new PersistentTSpinSearchSession(fixture.Request, options);
        PersistentSearchSnapshot? snapshot = null;
        for (var slice = 0; slice < 100 && session.CanContinue; slice++)
        {
            snapshot = session.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1));
            if (snapshot.Metrics.BeamStack.IsExhausted) break;
        }
        Require(snapshot is not null && snapshot.Metrics.BeamStack.States > 0 &&
            snapshot.Metrics.BeamStack.IsProvisional && snapshot.Metrics.GeneratorSchedule.Any(item =>
                item.GeneratorKind == CandidateGeneratorKind.BeamStack && item.Quanta > 0) &&
            snapshot.Metrics.GeneratorSchedule.Any(item => item.GeneratorKind == CandidateGeneratorKind.GoalDirectedDfs && item.Quanta > 0),
            "An auxiliary lane starved its exact anchor or lacked separate diagnostics.");
        Require(!PersistentSearchOptions.ForProfile(SearchExecutionProfile.LivePreview).EnableBeamStack,
            "An unbenchmarked auxiliary lane became a live default.");
    }

    private static void InterruptedBfs()
    {
        var fixture = Fixture("tsd-seven/d00/s38/strict");
        using var cancelled = new CancellationTokenSource();
        var provider = new CancelOnceKickProvider(cancelled);
        var movement = new MovementRuleProfile(provider.ProfileId, provider, true, true);
        var request = new GoalDirectedSearchRequest(fixture.Request.InitialBoard, fixture.Request.PieceFlow,
            movement, fixture.Request.SpinRules, fixture.Request.SearchOptions);
        using var interrupted = new OrderedBeamStackCursor(request, fixture.Goal, new SearchReachabilityCache(0L), 1);
        using var reference = new OrderedBeamStackCursor(fixture.Request, fixture.Goal, new SearchReachabilityCache(0L), 1);
        var memory = interrupted.EstimatedMemoryBytes;
        Throws<OperationCanceledException>(() => interrupted.Step(cancelled.Token));
        Require(interrupted.States == 0 && interrupted.EstimatedMemoryBytes == memory && !interrupted.IsComplete,
            "A Core cancellation committed a partial beam query or discarded its pending root.");
        Require(Drain(interrupted).SequenceEqual(Drain(reference)) && interrupted.States == reference.States,
            "Resuming an interrupted Core query lost or changed a finite ordered beam witness.");
        static IReadOnlyList<string> Drain(OrderedBeamStackCursor cursor)
        {
            var result = new List<string>();
            for (var step = 0; step < 100_000 && !cursor.IsComplete; step++)
                if (cursor.Step(CancellationToken.None) is { } placements)
                    result.Add(string.Join(";", placements.Select(piece => $"{piece.Piece}:{piece.Rotation}:{piece.OriginX}:{piece.OriginY}")));
            Require(cursor.IsComplete, "Cancelled beam comparison did not exhaust.");
            return result;
        }
    }

    private sealed class CancelOnceKickProvider(CancellationTokenSource source) : IRotationKickProvider
    {
        private bool _cancelled;
        public string ProfileId => MovementRuleProfile.TetrioSrsPlus.KickProvider.ProfileId;
        public IReadOnlyList<RotationKickAttempt> GetKickAttempts(CellKind piece, RotationState from, RotationState to)
        {
            if (!_cancelled) { _cancelled = true; source.Cancel(); }
            return MovementRuleProfile.TetrioSrsPlus.KickProvider.GetKickAttempts(piece, from, to);
        }
    }

    internal static FixtureData Fixture(string id, PieceFlowHoldAction first = PieceFlowHoldAction.None)
    {
        var seed = Corpus.Single(item => item.Id == id);
        var pieces = seed.Placements.Select(item => item.Piece).Append(CellKind.T).ToArray();
        var plan = new PieceFlowPlan(pieces.Select((piece, index) => new PieceTurn(index, piece,
            index == 0 ? first : PieceFlowHoldAction.None)), pieces.Length - 1);
        var input = first switch
        {
            PieceFlowHoldAction.StoreCurrentAndTakeNext => new PieceFlowInput(CellKind.O, pieces, HoldKnowledge.KnownEmpty),
            PieceFlowHoldAction.SwapKnownPiece => new PieceFlowInput(CellKind.O, pieces.Skip(1), HoldKnowledge.KnownPiece, pieces[0]),
            _ => new PieceFlowInput(pieces[0], pieces.Skip(1), holdAvailable: false),
        };
        var request = Request(seed, input);
        var placements = seed.Placements.Select(item => new PlacedPieceTemplate(new(item.OccurrenceIndex, item.Piece),
            item.Rotation, item.OriginX, item.OriginY)).ToArray();
        var goal = new PatternGoalBuilder().TryBuild(seed.Board, seed.Terminal, seed.ClearRows, SearchBitboard.Empty,
            placements, plan, request.MovementRules, true, CancellationToken.None, out var reason);
        Require(goal is not null, $"Known beam goal rejected: {id}/{reason}.");
        return new(seed, request, plan, goal!);
    }
    internal static GoalDirectedSearchRequest Request(PatternConstructionSeed seed, PieceFlowInput? input = null, SearchBoard? board = null) =>
        new(board ?? seed.Board, input ?? new(seed.Placements[0].Piece,
            seed.Placements.Skip(1).Select(item => item.Piece).Append(CellKind.T), holdAvailable: false),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new(MaxTotalPieces: seed.TotalPieceCount));
    private static BeamStackCandidateWork Work(FixtureData fixture, BeamStackOptions? options = null) =>
        new(fixture.Request, new([fixture.Plan], PieceFlowAnalysisStatus.Complete), new SearchReachabilityCache(16L * 1024 * 1024),
            options ?? TestOptions, (_, clear) => clear == fixture.Goal.TargetClearRows.Count ? [fixture.Goal] : []);
    private static RunResult Run(FixtureData fixture, BeamStackOptions? options = null, long quantum = 1024, bool stopAfterFirst = false)
    {
        using var work = Work(fixture, options);
        var pool = new CandidatePool();
        var seen = new HashSet<string>();
        var paths = new List<RankedTerminalPath>();
        for (var slice = 0; slice < 200_000 && !work.IsExhausted && (!stopAfterFirst || paths.Count == 0); slice++)
            work.Advance(new(TimeSpan.FromSeconds(2), quantum, 100, 100), pool, seen, paths.Add, CancellationToken.None);
        Require(work.IsExhausted || (stopAfterFirst && paths.Count > 0), "Beam fixture failed to reach its requested terminal condition.");
        return new(paths, work.Metrics);
    }
    internal sealed record FixtureData(PatternConstructionSeed Seed, GoalDirectedSearchRequest Request, PieceFlowPlan Plan, TSpinGoal Goal);
    private sealed record RunResult(IReadOnlyList<RankedTerminalPath> Paths, BeamStackMetrics Metrics);
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
