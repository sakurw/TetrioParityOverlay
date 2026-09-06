using System.Diagnostics;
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

internal static class PositiveFrontierBenchmark
{
    internal static void Run(BenchmarkOptions options)
    {
        var fixture = Prepare();
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        { _ = Measure(fixture, false, -1); _ = Measure(fixture, true, -1); }
        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        foreach (var imported in sample % 2 == 0 ? new[] { false, true } : new[] { true, false })
            samples.Add(Measure(fixture, imported, sample));
        AnytimeBenchmarkOutput.Write(new
        {
            Schema = "tetrio-positive-frontier-focused-comparison-v1",
            Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = "Focused fixed-goal microbenchmark, not the full production goal stream or a live default. " +
                "A real Core two-lock prefix with no terminal proof is retained; only its first lock actually advances the root. " +
                "Fresh child expands the entire fixed goal; imported child expands a positive subset, so their full path sets need not match. " +
                "Every emitted path is independently audited outside the timer. Both start with empty reachability caches. " +
                "Parent preparation excluded; child construction included. First result is a slice-publication upper bound. No sleep/forced GC. All auxiliary results remain provisional.",
            fixture.ParentPrefixCoreStates, fixture.ParentDag, Source = fixture.SourceId,
            Corpus = AnytimeBenchmarkOutput.CorpusReceipt([fixture.Scenario]), Samples = samples,
        }, options);
    }

    private static object Measure(Fixture fixture, bool imported, int sample)
    {
        var allocated = GC.GetAllocatedBytesForCurrentThread();
        var started = Stopwatch.GetTimestamp();
        var cache = new SearchReachabilityCache(16L * 1024 * 1024);
        var goal = fixture.Seed.Goal;
        using var work = new BeamStackCandidateWork(fixture.Request,
            new(imported ? [] : [goal.PieceFlowPlan], PieceFlowAnalysisStatus.Complete), cache,
            new(1, 3_000_000, 128L * 1024 * 1024),
            (_, clear) => clear == goal.TargetClearRows.Count ? [goal] : [],
            positiveSeeds: imported ? [fixture.Seed] : null);
        var pool = new CandidatePool(); var seen = new HashSet<string>(); var paths = new List<RankedTerminalPath>();
        double? first = null;
        for (var slice = 0; slice < 100_000 && !work.IsExhausted; slice++)
        {
            work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1), pool, seen, paths.Add, CancellationToken.None);
            if (first is null && paths.Count > 0) first = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        }
        var elapsed = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        var bytes = GC.GetAllocatedBytesForCurrentThread() - allocated;
        var metrics = work.Metrics;
        if (!work.IsExhausted || paths.Count == 0 || !metrics.IsProvisional ||
            imported && metrics.ImportedExactVerifiedCandidates == 0)
            throw new InvalidOperationException("Focused frontier benchmark failed its verified terminal condition.");
        var audit = AnytimeCandidateAudit.AuditPaths(fixture.Scenario, paths);
        return new { Variant = imported ? "positive-frontier" : "fresh-fixed-goal", Sample = sample,
            FirstResultMs = first, ElapsedMs = elapsed, AllocatedBytes = bytes, VerifiedPaths = paths.Count,
            DistinctFirstMoves = paths.Select(path => path.FirstMove).Distinct().Count(),
            cache.Hits, cache.Misses, cache.Evictions, Beam = metrics, Audit = audit };
    }

    private static Fixture Prepare()
    {
        var source = ProductionPatternCorpus.Create().Single(seed => seed.Id == "tsd-seven/d00/s3c/strict");
        var pieces = source.Placements.Select(piece => piece.Piece).Append(CellKind.T).ToArray();
        var input = new PieceFlowInput(pieces[0], pieces.Skip(1), holdAvailable: false);
        var request = new GoalDirectedSearchRequest(source.Board, input, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new(MaxTotalPieces: pieces.Length));
        var plan = new PieceFlowPlan(pieces.Select((piece, index) => new PieceTurn(index, piece, PieceFlowHoldAction.None)), pieces.Length - 1);
        var placements = source.Placements.Select(piece => new PlacedPieceTemplate(new(piece.OccurrenceIndex, piece.Piece),
            piece.Rotation, piece.OriginX, piece.OriginY)).ToArray();
        var goal = new PatternGoalBuilder().TryBuild(source.Board, source.Terminal, source.ClearRows, SearchBitboard.Empty,
            placements, plan, request.MovementRules, true, CancellationToken.None, out var reason) ??
            throw new InvalidOperationException("Focused parent goal rejected: " + reason);
        using var prefix = new OrderedPrefixCursor(request, plan, 2, new SearchReachabilityCache(16L * 1024 * 1024));
        PrefixWitness? witness = null;
        for (var step = 0; step < 100_000 && !prefix.IsComplete; step++)
        {
            var candidate = prefix.Step(CancellationToken.None);
            if (candidate is not null && candidate.Placements.Select(piece => piece.Mask).SequenceEqual(placements.Take(2).Select(piece => piece.Mask)))
            { witness = candidate; break; }
        }
        if (witness is null) throw new InvalidOperationException("Actual Core prefix was not found.");
        using var dag = new PositiveFrontierDag(request, ConstructionPolicy.StrictRelevant, 8);
        dag.Record(new(goal, witness.Board, witness.Flow, witness.Placements,
            goal.Core.FinalRotationAlternatives!.SurvivingBits(witness.Board.Occupancy, goal.Core.FinalRotationAlternatives.AllBits, false),
            SearchSessionKey.Create(request)));
        var first = placements[0];
        var board = new SearchBoard(source.Board.Occupancy | first.Mask);
        var next = new GoalDirectedSearchRequest(board, new(pieces[1], pieces.Skip(2), holdAvailable: true),
            request.MovementRules, request.SpinRules, request.SearchOptions);
        var boundary = new AuthoritativeSearchLock(source.Board, board, first.Piece, first.Mask, PieceFlowHoldAction.None,
            TetrominoGeometry.CreatePose(first.Piece, first.Rotation, first.OriginX, first.OriginY), 1, 1, 2, 1, 123);
        var match = dag.TryMatch(boundary, next, ConstructionPolicy.StrictRelevant) ?? throw new InvalidOperationException("Exact positive boundary failed.");
        return new(next, match.Seeds.Single(), new("positive-frontier-child", "Positive Core prefix reuse", board, next.PieceFlow,
            request.SearchOptions.MaxTotalPieces), source.Id, prefix.States, dag.Metrics);
    }
    private sealed record Fixture(GoalDirectedSearchRequest Request, PositiveFrontierSeed Seed, AnytimeScenario Scenario,
        string SourceId, long ParentPrefixCoreStates, PositiveFrontierMetrics ParentDag);
}
