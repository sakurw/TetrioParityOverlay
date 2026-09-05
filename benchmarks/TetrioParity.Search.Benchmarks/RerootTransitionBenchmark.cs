using System.Diagnostics;
using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class RerootTransitionBenchmark
{
    internal static void Run(BenchmarkOptions options)
    {
        for (var warmup = 0; warmup < options.WarmupIterations; warmup++)
        { _ = Measure(false, -1); _ = Measure(true, -1); }
        var samples = new List<object>();
        for (var sample = 0; sample < options.SamplesPerScenario; sample++)
        { samples.Add(Measure(false, sample)); samples.Add(Measure(true, sample)); }
        AnytimeBenchmarkOutput.Write(new
        {
            Schema = "tetrio-reroot-transition-comparison-v1",
            Environment = AnytimeBenchmarkOutput.EnvironmentReceipt(options),
            Protocol = "Real strict N=2 setup-L/held-T root is exhausted before timing. Only the authoritative first L lock advances the root. " +
                "Compare first publication after 1-tick quantum with a fresh child; initialization is indivisible and included. Then a 1-state/50-result/50-ordered slice revalidates retained suffixes. " +
                "Additional BFS misses subtract the parent's cumulative cache counter. Parent preparation work is reported but excluded from transition timing. " +
                "Reuse reduces expensive BFS work; suffix re-verification may add ordered calls, so no claim that every counter improves. Mismatch injects one unexpected hidden cell and must reject all suffix reuse.",
            Samples = samples,
        }, options);
    }

    private static object Measure(bool mismatch, int sample)
    {
        var scenario = AnytimeBenchmarkCorpus.Create().First(scenario => scenario.Id == "held-t");
        var configuration = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        {
            ConstructionPolicy = ConstructionPolicy.StrictRelevant, CumulativeCpuLimit = TimeSpan.FromSeconds(30),
            CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000,
        };
        GoalDirectedSearchRequest Request(SearchBoard board, PieceFlowInput flow) => new(board, flow,
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: 2), structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 100_000));
        using var root = new PersistentTSpinSearchSession(Request(scenario.Board, scenario.Flow), configuration);
        PersistentSearchSnapshot? prepared = null;
        while (root.CanContinue) prepared = root.Advance(new(TimeSpan.FromMilliseconds(100), 10_000, 1000, 1000));
        if (prepared!.Result.CoverageStatus != SearchCoverageStatus.CompleteInScope) throw new InvalidOperationException("Reroot preparation did not complete.");
        var path = root.CandidatePool.Paths.First(path => path.Construction.ActualTotalPieceCount == 2 &&
            path.Construction.Steps[0].HoldAction == PieceFlowHoldAction.None);
        var firstMove = path.Construction.Steps[0];
        var mask = AnytimeBenchmarkCorpus.Mask(firstMove.Pose.Cells);
        var childBoard = new SearchBoard(scenario.Board.Occupancy | mask);
        if (mismatch) childBoard = childBoard.WithCell(9,39);
        var childFlow = new PieceFlowInput(scenario.Flow.NextQueue[0], scenario.Flow.NextQueue.Skip(1),
            HoldKnowledge.KnownPiece, CellKind.T);
        var childRequest = Request(childBoard, childFlow);
        var boundary = new AuthoritativeSearchLock(scenario.Board, childBoard, CellKind.L, mask,
            firstMove.HoldAction, firstMove.Pose, 5, 10, 11, 3, 200);
        var beforeMisses = prepared.Metrics.ReachabilityMisses;
        var started = Stopwatch.GetTimestamp();
        using var reused = root.CreateSuccessor(childRequest, configuration, boundary);
        var firstReused = reused.Advance(new(TimeSpan.FromTicks(1), 1, 1, 1));
        var reusedFirstMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        var initialAdditionalMisses = firstReused.Metrics.ReachabilityMisses - beforeMisses;
        started = Stopwatch.GetTimestamp();
        using var fresh = new PersistentTSpinSearchSession(childRequest, configuration);
        var firstFresh = fresh.Advance(new(TimeSpan.FromTicks(1), 1, 1, 1));
        var freshFirstMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
        var sameFirst = firstReused.Result.TopCandidates.Select(move => (move.Key, move.Rank))
            .SequenceEqual(firstFresh.Result.TopCandidates.Select(move => (move.Key, move.Rank)));
        var continued = reused.Advance(new(TimeSpan.FromSeconds(1), 1, 50, 50));
        var validReuse = mismatch ? continued.Metrics.Reuse.Status == SearchRerootStatus.Rejected &&
            continued.Metrics.Reuse.ReusedTerminalSuffixes == 0 : continued.Metrics.Reuse.Status == SearchRerootStatus.ExactChild &&
            continued.Metrics.Reuse.ReusedTerminalSuffixes > 0 && initialAdditionalMisses < firstFresh.Metrics.ReachabilityMisses;
        if (!sameFirst || !validReuse) throw new InvalidOperationException("Reroot benchmark correctness/reduced-BFS check failed.");
        return new
        {
            ScenarioId = mismatch ? "reroot-mismatch" : "exact-reroot-success", Sample = sample,
            ParentActiveMs = prepared.Metrics.ActiveElapsed.TotalMilliseconds,
            ParentStates = prepared.Metrics.StructuralStates, ParentOrdered = prepared.Metrics.OrderedVerifications,
            ReusedFirstPublicationMs = reusedFirstMs, FreshFirstPublicationMs = freshFirstMs,
            ReusedAdditionalBfsMisses = initialAdditionalMisses, FreshBfsMisses = firstFresh.Metrics.ReachabilityMisses,
            SameFirstMovesAndRanks = sameFirst, continued.Metrics.Reuse,
            ReusedSessionNewStructuralStates = continued.Metrics.StructuralStates,
            ReusedSessionNewOrderedCalls = continued.Metrics.OrderedVerifications,
            FirstPublicationTopFive = firstReused.Result.TopCandidates.Select(move => new { move.Key, move.Rank }).ToArray(),
        };
    }
}
