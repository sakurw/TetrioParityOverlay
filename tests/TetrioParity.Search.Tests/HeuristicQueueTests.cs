using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class HeuristicQueueTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("multi-queue portfolio preserves exact HOLD paths and all origin counters across arbitrary slices", ResumeMetrics);
        run("multi-queue portfolio cancellation and bounded exhaustion never certify coverage", CancellationAndBoundedFrontier);
    }
    private static HeuristicPortfolioOptions Options => new(MaxPlansPerDepth: 1, MaxRestartsPerLane: 4,
        GoalLookaheadSteps: 48, GoalReservoirSize: 4, GoalsPerRestart: 2, MaxActiveFrontiers: 3,
        StructuralStatesPerRestart: 128, StructuralResultsPerRestart: 4, OrderedVerificationsPerRestart: 4, FrontierStateQuantum: 7);

    private static void ResumeMetrics()
    {
        var request = SearchRerootTests.Request();
        using var unit = Create(request, Options);
        using var batch = Create(request, Options);
        var first = Drain(unit, 1);
        var second = Drain(batch, 37);
        Require(first.Count > 0 && first.Select(path => path.GameplayPathKey).Order().SequenceEqual(
            second.Select(path => path.GameplayPathKey).Order()), "Slice boundaries changed the actual multi-queue gameplay set.");
        Require(unit.QueueMetrics.SequenceEqual(batch.QueueMetrics), "Public slice size changed queue reservations or origin accounting.");
        Require(unit.Metrics with { EstimatedResidentBytes = 0 } == batch.Metrics with { EstimatedResidentBytes = 0 },
            "Queue integration removed the existing deterministic portfolio counters.");
        var queues = unit.QueueMetrics;
        Require(queues.Count == 9 && queues.Sum(queue => queue.States) == unit.States &&
            queues.Sum(queue => queue.Results) == unit.StructuralResults &&
            queues.Sum(queue => queue.OrderedCalls) == unit.OrderedCalls &&
            queues.Sum(queue => queue.ExactVerified) == unit.Metrics.ExactVerifiedCandidates &&
            queues.Sum(queue => queue.NewPaths) == first.Count &&
            queues.Sum(queue => queue.NewFirstMoves) == first.Select(path => path.FirstMove).Distinct().Count(),
            "A shared sample, resumed cursor, or delayed proof was charged to no queue or more than once.");
        TwoPieceExactOracle.VerifyAll(request, first, 2);
    }

    private static void CancellationAndBoundedFrontier()
    {
        var request = SearchRerootTests.Request(maximum: 7);
        var options = Options with { MaxRestartsPerLane = 1, GoalLookaheadSteps = 1, GoalReservoirSize = 1,
            GoalsPerRestart = 1, MaxActiveFrontiers = 1, StructuralStatesPerRestart = 1,
            StructuralResultsPerRestart = 1, OrderedVerificationsPerRestart = 1, FrontierStateQuantum = 1 };
        using var work = new HeuristicPortfolioWork(request, new TetrioParity.Search.PieceFlow.PieceFlowAnalyzer().Analyze(request.PieceFlow, 7),
            options, new SearchReachabilityCache(0L), new PlacementCatalogCache(0L));
        using var stop = new CancellationTokenSource(); stop.Cancel();
        var before = work.EstimatedMemoryBytes;
        Throws<OperationCanceledException>(() => work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1),
            new(), new HashSet<string>(), _ => { }, stop.Token));
        Require(work.States == 0 && work.QueueMetrics.All(queue => queue.Quanta == 0) &&
            work.EstimatedMemoryBytes == before && !work.IsExhausted, "Pre-cancellation dropped or advanced queued work.");
        _ = Drain(work, 1);
        Require(work.Metrics.IsProvisional && work.Metrics.GoalEnumerationFrontiersDropped > 0 && work.IsExhausted,
            "A bounded reservoir/restart was relabeled as an exact coverage proof.");
        work.Dispose();
        Require(work.EstimatedMemoryBytes == 0, "Disposed portfolio retained charged live frontier resources.");
    }

    private static HeuristicPortfolioWork Create(GoalDirectedSearchRequest request, HeuristicPortfolioOptions options) =>
        new(request, GoalWorkQueueTests.ActualFlow(request), options,
            new SearchReachabilityCache(16L * 1024 * 1024), new PlacementCatalogCache(16L * 1024 * 1024));
    private static List<RankedTerminalPath> Drain(HeuristicPortfolioWork work, long quantum)
    {
        var pool = new CandidatePool();
        var seen = new HashSet<string>();
        var paths = new List<RankedTerminalPath>();
        for (var turn = 0; turn < 100000 && !work.IsExhausted; turn++)
            work.Advance(new(TimeSpan.FromSeconds(1), quantum, quantum == 1 ? 1 : 3, quantum == 1 ? 1 : 2),
                pool, seen, paths.Add);
        Require(work.IsExhausted, "A finite operational portfolio did not exhaust.");
        return paths;
    }
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
