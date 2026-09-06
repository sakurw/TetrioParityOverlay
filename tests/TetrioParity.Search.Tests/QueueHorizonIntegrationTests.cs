using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Goals;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class QueueHorizonIntegrationTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("NEXT5 held-T seven-piece TSD and TST replay for all seven possible fresh spawns", SevenPieceProofs);
        run("NEXT5 real flow discovers seven-piece prefix-kernel candidates within default limits", PrefixDiscovery);
        run("queue-end beam retains known prefixes but never invents an unknown endpoint state", BeamDiscovery);
        run("queue-end spawn safety is checked after actual setup and rejects an I-only blocker", FinalBoardGuard);
        run("queue-end reroot preserves or discharges the terminal prerequisite using new exact NEXT", Reroot);
    }

    private static void SevenPieceProofs()
    {
        foreach (var name in new[] { "tsd-seven", "tst-seven" })
        {
            var fixture = Limited($"{name}/d00/s3f/strict");
            Require(fixture.Request.PieceFlow.NextQueue.Count == 5 && fixture.Plan.TotalPieceCount == 7 &&
                fixture.Plan.TerminalPrerequisite == PieceFlowTerminalPrerequisite.UnknownFreshSpawnThenKnownHeldT,
                "A seven-piece live fixture contains an extra observed NEXT or lacks its explicit prerequisite.");
            var paths = Prove(fixture);
            Require(paths.Count > 0 && paths.All(path => path.Construction.Simulation.ClearedRows.Count == fixture.Seed.ClearRows.Count),
                "The NEXT5 witness did not prove its original TSD/TST.");
            VerifyEveryFreshSpawn(fixture.Request, paths);
            var trie = new VerifiedPlanTrie(fixture.Request, ConstructionPolicy.StrictRelevant);
            foreach (var path in paths) trie.Add(path);
            Require(trie.PathCount == paths.Count && Descendants(trie.Root).All(node => node.State.CurrentPiece is not null &&
                node.State.LockedPieceCount <= 5), "A queue-end unknown CURRENT was stored as an exact DAG node.");
            Console.WriteLine($"INFO NEXT5 {name}: verified={paths.Count}, checked-fresh-kinds=7, DAG-nodes={trie.NodeCount}");
        }
    }

    private static void PrefixDiscovery()
    {
        var source = OrderedPrefixKernelTests.Fixture("tsd-seven", 2);
        var fixture = Limited(source.Full.Id);
        var flow = new PieceFlowAnalyzer().Analyze(fixture.Request.PieceFlow, 7);
        var result = OrderedPrefixKernelTests.Run(fixture.Request, flow, source.Database, new OrderedPrefixKernelOptions());
        Require(result.Paths.Count > 0 && result.Paths.All(path => path.Construction.ActualTotalPieceCount == 7 &&
            path.Construction.PlannedGoal.PieceFlowPlan.TerminalPrerequisite != PieceFlowTerminalPrerequisite.None) &&
            result.Metrics.IsProvisional && result.Metrics.BidirectionalJoins > 0,
            $"The real NEXT5 portfolio did not discover a safe seven-piece join: {result.Metrics}.");
        VerifyEveryFreshSpawn(fixture.Request, result.Paths);
        Console.WriteLine($"INFO NEXT5 prefix: plans={flow.Plans.Count}, paths={result.Paths.Count}, states={result.Metrics.States}");
    }

    private static void BeamDiscovery()
    {
        var fixture = Limited("tsd-seven/d00/s38/strict");
        var receipts = new List<CorePrefixFrontier>();
        using var work = new BeamStackCandidateWork(fixture.Request,
            new([fixture.Plan], PieceFlowAnalysisStatus.Incomplete, [PieceFlowCompleteness.UnknownQueueSuffix]),
            new SearchReachabilityCache(16L * 1024 * 1024),
            new(1, 100_000, 64L * 1024 * 1024), (_, clear) => clear == 2 ? [fixture.Goal] : [], receipts.Add);
        var pool = new CandidatePool(); var seen = new HashSet<string>(); var paths = new List<RankedTerminalPath>();
        for (var slice = 0; slice < 20_000 && !work.IsExhausted; slice++)
            work.Advance(new(TimeSpan.FromSeconds(1), 100, 100, 100), pool, seen, paths.Add, CancellationToken.None);
        Require(work.IsExhausted && paths.Count > 0 && receipts.Count > 0 &&
            receipts.All(receipt => receipt.Placements.Count < fixture.Goal.SetupPieceCount),
            "The beam discarded the terminal-HOLD plan or minted an unknown-flow positive receipt.");
        VerifyEveryFreshSpawn(fixture.Request, paths);
    }

    private static void FinalBoardGuard()
    {
        var fixture = BeamStackTests.Fixture("tsd-seven/d00/s38/strict");
        var ready = new SearchBoard(fixture.Request.InitialBoard.Occupancy |
            fixture.Seed.Placements.Aggregate(SearchBitboard.Empty, (mask, piece) => mask | piece.Mask));
        var initial = ready.WithCell(6, 18);
        Require(TerminalPrerequisiteRules.AllFreshSpawnsLegal(initial), "The guard fixture was already spawn blocked.");
        var input = new PieceFlowInput(CellKind.I, [], HoldKnowledge.KnownPiece, CellKind.T);
        var conditional = new PieceFlowAnalyzer().Analyze(input, 2).Plans.Single(plan => plan.TotalPieceCount == 2);
        var ordinary = new PieceFlowPlan(conditional.Turns, 1);
        var placement = new PlacedPieceTemplate(new(0, CellKind.I), RotationState.Right, 4, 19);
        var final = new SearchBoard(initial.Occupancy | placement.Mask);
        Require(final.IsOccupied(6, 22) && !TerminalPrerequisiteRules.AllFreshSpawnsLegal(final),
            "The reachable setup did not create the I-only fresh spawn blocker.");
        var core = fixture.Goal.Core;
        TSpinGoal Goal(PieceFlowPlan plan) => new(core, new(0, 10, 0, 40), plan, 0, null);
        var verifier = new OrderedConstructionVerifier();
        var normal = verifier.VerifyWithOptions(initial, Goal(ordinary), [placement], ordinary,
            fixture.Request.MovementRules, fixture.Request.SpinRules, new(false));
        var guarded = verifier.VerifyWithOptions(initial, Goal(conditional), [placement], conditional,
            fixture.Request.MovementRules, fixture.Request.SpinRules, new(false));
        Require(normal.Constructions.Count > 0 && guarded.Constructions.Count == 0 &&
            guarded.Diagnostics.UnreachablePlacementPrunes > 0,
            "A final T spawn alone wrongly certified the unknown fresh CURRENT before HOLD.");
        var request = new GoalDirectedSearchRequest(initial, input, fixture.Request.MovementRules,
            fixture.Request.SpinRules, new(MaxTotalPieces: 2, RequireConstructionRelevance: false));
        var layer = new TwoPieceExactLayer(request); var candidates = new List<RankedTerminalPath>();
        while (!layer.IsComplete) layer.Advance(new(TimeSpan.FromSeconds(1), 10_000, 1000, 1000), candidates.Add);
        Require(candidates.All(path => path.Construction.BeforeTerminalBoard != final),
            "The independent two-piece lane bypassed the queue-end spawn guard.");
    }

    private static void Reroot()
    {
        var fixture = Limited("tsd-seven/d00/s38/strict");
        var path = Prove(fixture).First();
        var first = path.Construction.Steps[0];
        var board = new SearchBoard(fixture.Request.InitialBoard.Occupancy | first.Template!.Mask);
        var options = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewBalanced) with
        { CumulativeCpuLimit = TimeSpan.FromSeconds(30), CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000 };
        foreach (var appendKnown in new[] { false, true })
        {
            using var root = new PersistentTSpinSearchSession(fixture.Request, options);
            root.VerifiedPlans.Add(path);
            var queue = fixture.Request.PieceFlow.NextQueue.Skip(1);
            if (appendKnown) queue = queue.Append(CellKind.J);
            var next = new GoalDirectedSearchRequest(board, new(fixture.Request.PieceFlow.NextQueue[0], queue,
                HoldKnowledge.KnownPiece, CellKind.T, true), fixture.Request.MovementRules, fixture.Request.SpinRules,
                fixture.Request.SearchOptions);
            var boundary = new AuthoritativeSearchLock(fixture.Request.InitialBoard, board, first.Pose.Piece,
                first.Template.Mask, first.HoldAction, first.Pose, 1, 1, 2, 1, 123);
            using var successor = root.CreateSuccessor(next, options, boundary);
            PersistentSearchSnapshot? snapshot = null;
            for (var slice = 0; slice < 100 && successor.CanContinue; slice++)
            {
                snapshot = successor.Advance(new(TimeSpan.FromMilliseconds(50), 10, 10, 10));
                if (snapshot.Metrics.Reuse.ReusedTerminalSuffixes > 0) break;
            }
            Require(snapshot?.Metrics.Reuse.ReusedTerminalSuffixes > 0, "A valid conditional suffix was lost at reroot.");
            var reused = successor.CandidatePool.Paths.Where(candidate => candidate.Construction.ActualTotalPieceCount == 3).ToArray();
            Require(reused.Length > 0 && reused.All(candidate =>
                (candidate.Construction.PlannedGoal.PieceFlowPlan.TerminalPrerequisite == PieceFlowTerminalPrerequisite.None) == appendKnown),
                "Reroot dropped the old condition without evidence or failed to discharge it after new NEXT evidence.");
            if (appendKnown) TwoPieceExactOracle.VerifyAll(next, reused, 3);
            else VerifyEveryFreshSpawn(next, reused);
        }
    }

    private static BeamStackTests.FixtureData Limited(string id)
    {
        var original = BeamStackTests.Fixture(id);
        var pieces = original.Seed.Placements.Select(piece => piece.Piece).ToArray();
        var input = new PieceFlowInput(pieces[0], pieces.Skip(1), HoldKnowledge.KnownPiece, CellKind.T);
        var request = BeamStackTests.Request(original.Seed, input);
        var plan = new PieceFlowAnalyzer().Analyze(input, pieces.Length + 1).Plans.Single(candidate =>
            candidate.TotalPieceCount == pieces.Length + 1 && candidate.Turns.SkipLast(1).All(turn => !turn.UsesHold) &&
            candidate.Turns[^1].HoldAction == PieceFlowHoldAction.SwapKnownPiece);
        var goal = new TSpinGoal(original.Goal.Core, original.Goal.Envelope, plan, original.Goal.MinLineFillPieces, original.Goal.LowerBandAxisColumn);
        return original with { Request = request, Plan = plan, Goal = goal };
    }

    private static IReadOnlyList<RankedTerminalPath> Prove(BeamStackTests.FixtureData fixture)
    {
        var placements = fixture.Seed.Placements.Select(piece => new PlacedPieceTemplate(new(piece.OccurrenceIndex, piece.Piece),
            piece.Rotation, piece.OriginX, piece.OriginY)).ToArray();
        return new OrderedConstructionVerifier().Verify(fixture.Request.InitialBoard, fixture.Goal, placements, fixture.Plan,
            fixture.Request.MovementRules, fixture.Request.SpinRules).Constructions.Select(construction =>
                new OrderedParityEvaluator().Evaluate(construction, fixture.Request.KnownEventAxisColumn)).ToArray();
    }

    private static void VerifyEveryFreshSpawn(GoalDirectedSearchRequest request, IReadOnlyList<RankedTerminalPath> paths)
    {
        foreach (var fresh in Enum.GetValues<CellKind>().Where(TetrominoGeometry.IsTetromino))
        {
            var concrete = new GoalDirectedSearchRequest(request.InitialBoard,
                new(request.PieceFlow.CurrentPiece, request.PieceFlow.NextQueue.Append(fresh), request.PieceFlow.HoldKnowledge,
                    request.PieceFlow.HeldPiece, request.PieceFlow.HoldAvailable), request.MovementRules, request.SpinRules, request.SearchOptions);
            foreach (var path in paths)
                Require(new ReachableLockEnumerator().Enumerate(path.Construction.BeforeTerminalBoard.ToBoardSnapshot(), fresh,
                    request.MovementRules, CancellationToken.None).Locks.Count > 0, "A possible concrete fresh CURRENT cannot spawn in Core.");
            TwoPieceExactOracle.VerifyAll(concrete, paths, paths[0].Construction.ActualTotalPieceCount);
        }
    }

    private static IEnumerable<VerifiedPlanNode> Descendants(VerifiedPlanNode node)
    {
        yield return node;
        foreach (var child in node.Children.Values.Distinct())
        foreach (var descendant in Descendants(child)) yield return descendant;
    }
    private static void Require(bool value, string message) { if (!value) throw new InvalidOperationException(message); }
}
