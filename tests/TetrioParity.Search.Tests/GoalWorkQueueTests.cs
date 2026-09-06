using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class GoalWorkQueueTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("nine goal queues have independent primary priorities and explicit unknown hints", IndependentPriorities);
        run("multi-queue scheduler preserves all-depth coverage and exact clear 5:3:1 reservations", ProtectedShares);
        run("queue diagnostics retain originating proof attribution and immutable snapshots", DetachedOriginMetrics);
        run("independent bounded reservoirs share candidates without composite-score loss", SharedReservoir);
        run("pattern-match priority uses the real shared index while uncomputed evidence stays unknown", ActualPatternHints);
        run("exact discovery queue accounting includes pending flushes and preserves real HOLD proofs", DiscoveryOriginAndCancellation);
    }

    private static void IndependentPriorities()
    {
        Require(Enum.GetValues<GoalWorkQueue>().Length == 9, "The portfolio no longer exposes exactly nine queue policies.");
        var low = new GoalWorkHints(0, 0, 0, 0, 0, 0);
        var high = new GoalWorkHints(99, 99, 99, 99, 99, 99);
        foreach (var queue in Enum.GetValues<GoalWorkQueue>())
        {
            var preferred = queue switch
            {
                GoalWorkQueue.MissingFill => high with { MissingFillCells = 0 },
                GoalWorkQueue.RotationAlternatives => low with { RotationAlternatives = 99 },
                GoalWorkQueue.PostSpinHole => high with { PostSpinHoles = 0 },
                GoalWorkQueue.ParityPotential => high with { ParityPotential = 0 },
                GoalWorkQueue.FirstMoveNovelty => low with { FirstMoveNovelty = 99 },
                GoalWorkQueue.PatternMatch => low with { PatternMatches = 99 },
                _ => low,
            };
            var other = queue is GoalWorkQueue.RotationAlternatives or GoalWorkQueue.FirstMoveNovelty or GoalWorkQueue.PatternMatch
                ? high with { RotationAlternatives = queue == GoalWorkQueue.RotationAlternatives ? 0 : 99,
                    FirstMoveNovelty = queue == GoalWorkQueue.FirstMoveNovelty ? 0 : 99,
                    PatternMatches = queue == GoalWorkQueue.PatternMatch ? 0 : 99 }
                : low with { MissingFillCells = queue == GoalWorkQueue.MissingFill ? 99 : 0,
                    PostSpinHoles = queue == GoalWorkQueue.PostSpinHole ? 99 : 0,
                    ParityPotential = queue == GoalWorkQueue.ParityPotential ? 99 : 0 };
            var leftClear = queue == GoalWorkQueue.TsdScarcity ? 2 : 3;
            var rightClear = queue == GoalWorkQueue.TstScarcity ? 2 : 3;
            var compare = GoalWorkQueueOrdering.Compare(queue, preferred, other, leftClear, rightClear);
            Require(queue == GoalWorkQueue.AnchorExact ? compare == 0 : compare < 0,
                $"Another feature overruled {queue}'s primary criterion.");
            Require(GoalWorkQueueOrdering.Compare(queue, new(), new(), 3, 3) == 0, "Unknown became fabricated priority evidence.");
        }
        Throws<ArgumentOutOfRangeException>(() => new GoalWorkHints(PostSpinHoles: -1).Validate());
    }

    private static void ProtectedShares()
    {
        var keys = Enumerable.Range(1, 7).SelectMany(depth => new[] { 3, 2, 1 }
            .Select(clear => new SearchBucketKey(depth, clear))).ToArray();
        var scheduler = new GoalWorkScheduler(keys.Reverse());
        scheduler.SetClearClassCounts(new Dictionary<int, int> { [1] = 10, [2] = 10, [3] = 10 });
        foreach (var key in keys)
            scheduler.UpdateHints(key, new(MissingFillCells: key.TargetClearCount == 1 ? 0 : 999,
                RotationAlternatives: key.TargetClearCount == 1 ? 999 : 0,
                PostSpinHoles: key.TargetClearCount == 1 ? 0 : 999, ParityPotential: 999,
                FirstMoveNovelty: 999, PatternMatches: 999));
        var firstDepths = new List<int>();
        for (var index = 0; index < keys.Length; index++)
        {
            Require(scheduler.TryNext(out var key, out var queue) && queue == GoalWorkQueue.AnchorExact,
                "A heuristic displaced the initial exact coverage pass.");
            if (index < 7) { firstDepths.Add(key.TotalPieceCount); Require(key.TargetClearCount == 3, "Initial depth did not start at TST."); }
            scheduler.ReportWork(key, queue, 1, 0, 0, 0, 0, 0, completed: false);
        }
        Require(firstDepths.SequenceEqual(Enumerable.Range(1, 7)), "Initial depth coverage changed.");
        var clears = new int[4];
        var anchors = new int[4];
        for (var turn = 0; turn < 9000; turn++)
        {
            Require(scheduler.TryNext(out var key, out var queue), "Unfinished exact work was lost.");
            clears[key.TargetClearCount]++;
            if (queue == GoalWorkQueue.AnchorExact) anchors[key.TargetClearCount]++;
            Require(queue != GoalWorkQueue.TstScarcity || key.TargetClearCount == 3, "TST scarcity stole another reserved clear.");
            Require(queue != GoalWorkQueue.TsdScarcity || key.TargetClearCount == 2, "TSD scarcity stole another reserved clear.");
            scheduler.ReportWork(key, queue, 1, 0, 0, 0, 0, 0, completed: false);
        }
        Require(clears[3] == 5000 && clears[2] == 3000 && clears[1] == 1000,
            $"Adversarial hints broke protected clear shares: {string.Join(',', clears)}.");
        Require(Enumerable.Range(1, 3).All(clear => anchors[clear] >= clears[clear] / 2) &&
            scheduler.BucketMetrics.All(bucket => bucket.Quanta > 1 && !bucket.Completed) &&
            scheduler.QueueMetrics.All(queue => queue.Quanta > 0), "An anchor, depth or eligible queue starved.");
        foreach (var key in keys) scheduler.ReportWork(key, 0, 0, 0, completed: true);
        Require(!scheduler.TryNext(out _), "Completed buckets re-entered a priority view.");
    }

    private static void DetachedOriginMetrics()
    {
        var scheduler = new GoalWorkScheduler([new(2, 3)]);
        Require(scheduler.TryNext(out var key, out var queue), "Missing anchor.");
        scheduler.ReportWork(key, queue, 7, 2, 0, 0, 0, 0, completed: false);
        var old = scheduler.QueueMetrics;
        scheduler.ReportQueueWork(GoalWorkQueue.PatternMatch, ordered: 1, exactVerified: 2, newPaths: 1, newFirstMoves: 1);
        var current = scheduler.QueueMetrics;
        Require(old.Single(item => item.Queue == GoalWorkQueue.PatternMatch).ExactVerified == 0 &&
            current.Single(item => item.Queue == GoalWorkQueue.PatternMatch) is
            { OrderedCalls: 1, ExactVerified: 2, NewPaths: 1, NewFirstMoves: 1, Quanta: 0 } &&
            current.Single(item => item.Queue == GoalWorkQueue.AnchorExact) is { States: 7, Results: 2 },
            "A later proof flush mutated a snapshot or moved to the currently selected queue.");
        Require(current is ICollection<GoalWorkQueueMetrics> { IsReadOnly: true }, "Queue metrics expose a mutable live list.");
    }

    private static void SharedReservoir()
    {
        var firstGoal = SyntheticGoal(3);
        var secondGoal = SyntheticGoal(6);
        var first = new HeuristicGoalSample(firstGoal, HeuristicGoalKey.From(firstGoal),
            new(MissingFillCells: 0, PostSpinHoles: 20), 1, 0);
        var second = new HeuristicGoalSample(secondGoal, HeuristicGoalKey.From(secondGoal),
            new(MissingFillCells: 20, PostSpinHoles: 0), 2, 1);
        var window = new HeuristicSamplingWindow(1, 2, GoalWorkQueue.AnchorExact);
        window.Consider(first); window.Consider(second);
        var consumed = new HashSet<HeuristicGoalKey>();
        Require(ReferenceEquals(first, window.Best(GoalWorkQueue.AnchorExact, consumed)) &&
            ReferenceEquals(first, window.Best(GoalWorkQueue.MissingFill, consumed)) &&
            ReferenceEquals(second, window.Best(GoalWorkQueue.PostSpinHole, consumed)),
            "Single composite admission erased a different queue's best shared candidate.");
        consumed.Add(first.Key);
        Require(window.Best(GoalWorkQueue.MissingFill, consumed) is null &&
            ReferenceEquals(second, window.Best(GoalWorkQueue.PostSpinHole, consumed)), "A consumed goal was fabricated or lost in another view.");
        Require(window.EstimatedMemoryBytes <= 1024 + 9 * 4096 + 2 * 768, "A one-entry-per-view reservoir exceeded its declared bound.");
    }

    private static void ActualPatternHints()
    {
        var seed = ProductionPatternCorpus.Create().Single(item => item.Id == "tsd-seven/d00/s3f/strict");
        var plan = new PieceFlowPlan(seed.Placements.Select((piece, index) => new PieceTurn(index, piece.Piece, PieceFlowHoldAction.None))
            .Append(new(seed.Placements.Count, CellKind.T, PieceFlowHoldAction.None)), seed.Placements.Count);
        var request = new GoalDirectedSearchRequest(seed.Board,
            new(seed.Placements[0].Piece, seed.Placements.Skip(1).Select(piece => piece.Piece).Append(CellKind.T), holdAvailable: false),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new(MaxTotalPieces: 7));
        var placements = seed.Placements.Select(piece => new PlacedPieceTemplate(new(piece.OccurrenceIndex, piece.Piece),
            piece.Rotation, piece.OriginX, piece.OriginY)).ToArray();
        var goal = new PatternGoalBuilder().TryBuild(seed.Board, seed.Terminal, seed.ClearRows, default, placements,
            plan, request.MovementRules, true, CancellationToken.None, out _) ?? throw new InvalidOperationException("Real pattern goal rejected.");
        var options = ProductionPatternDatabase.DefaultOptions();
        var generated = new OfflinePatternGenerator().GenerateConstructions([seed], options, request.MovementRules, request.SpinRules);
        var index = new PatternDatabaseIndex(ProductionPatternDatabase.Package([seed], generated, options, "queue-hint-test"));
        var builder = new GoalWorkHintBuilder(request, index);
        var hints = builder.Create(goal);
        Require(hints.PatternMatches > 0 && hints.RotationAlternatives > 0 && hints.MissingFillCells ==
            (goal.Core.LineRequiredMask & ~seed.Board.Occupancy).OccupiedCount, "Hints did not use the real matching template/goal conditions.");
        Require(new GoalWorkHintBuilder(request).Create(goal).PatternMatches is null, "No index was fabricated as zero real matches.");
        var core = goal.Core;
        var legacy = new TSpinGoal(new(core.TerminalT, core.TargetClearRows, core.LineRequiredMask, core.RequiredOccupied,
            core.RequiredEmpty, core.CornerMask, core.CoreMask), goal.Envelope, plan, goal.MinLineFillPieces, goal.LowerBandAxisColumn);
        Require(builder.Create(legacy).RotationAlternatives is null, "An uncomputed rotation set became a cached zero or known count.");
        var memory = builder.EstimatedMemoryBytes;
        using var stop = new CancellationTokenSource(); stop.Cancel();
        Throws<OperationCanceledException>(() => builder.Create(goal, stop.Token));
        Require(builder.EstimatedMemoryBytes == memory && ReferenceEquals(hints, builder.Create(goal)), "Cancellation mutated the positive hint cache.");
    }

    private static void DiscoveryOriginAndCancellation()
    {
        var request = SearchRerootTests.Request();
        var flow = ActualFlow(request);
        var paths = new List<RankedTerminalPath>();
        var pool = new CandidatePool();
        var seen = new HashSet<string>();
        using var work = new GoalDirectedDiscoveryWork(request, flow, new SearchReachabilityCache(16L * 1024 * 1024), paths.Add);
        using var stop = new CancellationTokenSource(); stop.Cancel();
        Throws<OperationCanceledException>(() => work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1), pool, seen, stop.Token));
        Require(work.StructuralStates == 0 && work.QueueMetrics.All(queue => queue.Quanta == 0), "Pre-cancellation reserved unseen exact work.");
        for (var turn = 0; turn < 20000 && !work.IsComplete && paths.Count == 0; turn++)
            work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1), pool, seen);
        Require(paths.Count > 0 && paths.All(path => path.Construction.Steps[^1].HoldAction != PieceFlowHoldAction.None),
            "Tiny queue quanta lost the real held-T construction.");
        var metrics = work.QueueMetrics;
        Require(metrics.Sum(queue => queue.States) == work.StructuralStates &&
            metrics.Sum(queue => queue.Results) == work.StructuralResults &&
            metrics.Sum(queue => queue.OrderedCalls) == work.OrderedVerifications &&
            metrics.Sum(queue => queue.NewPaths) == paths.Count &&
            metrics.Sum(queue => queue.NewFirstMoves) == paths.Select(path => path.FirstMove).Distinct().Count(),
            "Queue accounting missed a pending-only proof flush or double-counted structural work.");
        TwoPieceExactOracle.VerifyAll(request, paths, 2);
    }

    internal static PieceFlowAnalysis ActualFlow(GoalDirectedSearchRequest request) => new(
        [new PieceFlowAnalyzer().Analyze(request.PieceFlow, 2).Plans.First(plan => plan.TotalPieceCount == 2 &&
            plan.Turns[0].Piece == CellKind.L && plan.Turns[^1].HoldAction != PieceFlowHoldAction.None)], PieceFlowAnalysisStatus.Complete);
    private static TSpinGoal SyntheticGoal(int x)
    {
        var plan = new PieceFlowPlan([new(0, CellKind.O, PieceFlowHoldAction.None), new(1, CellKind.T, PieceFlowHoldAction.None)], 1);
        return new(new(TetrominoGeometry.CreatePose(CellKind.T, RotationState.Reverse, x, 0), [0, 1], default,
            default, default, default, default), new(0, 10, 0, 6), plan, 0, null);
    }
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
