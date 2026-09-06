using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class VerifiedPlanDagTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("verified DAG merges real seven-piece reordered prefixes while retaining every ordered witness", CanonicalGraph);
        run("verified DAG keeps explicit equal-piece HOLD edges at the same exact child", HoldWitnesses);
        run("verified DAG full keys counters and failed admission are exact detached positive evidence", KeysAndAccounting);
    }

    private static readonly Lazy<FixtureData> Fixture = new(CreateFixture);

    private static void CanonicalGraph()
    {
        var fixture = Fixture.Value;
        var paths = fixture.NoHold;
        Require(paths.Select(path => path.Construction.Steps[0].Template!.Mask).Distinct().Count() >= 2,
            "The Core fixture did not provide genuinely different first placements.");
        var trie = new VerifiedPlanTrie(fixture.Request, ConstructionPolicy.StrictRelevant);
        foreach (var path in paths) trie.Add(path);
        var common = paths.Select(path => Follow(trie, path, 3)).Distinct().ToArray();
        Require(common.Length == 1 && common[0].State.LockedPieceCount == 3,
            "Distinct ordered I prefixes did not merge into one identical complete state.");
        Require(common[0].TerminalSuffixes.Count == paths.Length &&
            common[0].TerminalSuffixes.Select(suffix => suffix.Path.GameplayPathKey).Distinct().Count() == paths.Length &&
            common[0].TerminalSuffixes.All(suffix => suffix.ConsumedPlacements == 3),
            "Canonical state sharing discarded an ordered terminal witness.");
        foreach (var path in paths)
        {
            var node = trie.Root;
            var board = fixture.Request.InitialBoard;
            for (var depth = 0; depth < path.Construction.Steps.Count - 1; depth++)
            {
                var step = path.Construction.Steps[depth];
                var move = Move(step);
                board = new(board.Occupancy | move.PlacedCells);
                node = node.Children[move];
                Require(node.State.Board == board && node.State.NextIndex == depth + 1 &&
                    node.State.LockedPieceCount == depth + 1 &&
                    node.State.CurrentPiece == fixture.Request.PieceFlow.NextQueue[depth] &&
                    node.State.HeldPiece == CellKind.I && node.State.HoldKnowledge == HoldKnowledge.KnownPiece &&
                    node.State.HoldAvailable, "A merged node lost exact board or known flow state.");
                Require(node.TerminalSuffixes.Any(suffix => ReferenceEquals(suffix.Path, path) &&
                    suffix.ConsumedPlacements == depth + 1), "A shared edge forgot its concrete ordered witness.");
            }
        }
        var nodes = Nodes(trie.Root);
        var metrics = trie.Metrics;
        var setupReferences = paths.Sum(path => (long)path.Construction.Steps.Count - 1);
        Require(metrics.CanonicalNodes == nodes.Count && metrics.Edges == nodes.Sum(node => (long)node.ChildCount) &&
            metrics.TranspositionHits == metrics.Edges - (metrics.CanonicalNodes - 1) &&
            metrics.SharedPrefixHits == setupReferences - metrics.Edges &&
            metrics.TranspositionHits > 0 && metrics.SharedPrefixHits > 0 &&
            metrics.TerminalSuffixReferences == setupReferences + paths.Length,
            "DAG storage counters do not describe actual canonical nodes, unique edges and shared witnesses.");
    }

    private static void HoldWitnesses()
    {
        var fixture = Fixture.Value;
        var first = fixture.NoHold[0];
        var mask = first.Construction.Steps[0].Template!.Mask;
        var swapped = fixture.Swapped.First(path =>
            path.Construction.Steps[0].Template!.Mask == mask);
        var trie = new VerifiedPlanTrie(fixture.Request, ConstructionPolicy.StrictRelevant);
        trie.Add(first);
        trie.Add(swapped);
        var firstNode = Follow(trie, first, 1);
        var swappedNode = Follow(trie, swapped, 1);
        Require(ReferenceEquals(firstNode, swappedNode) && trie.Root.ChildCount == 2 &&
            firstNode.TerminalSuffixes.Count == 2 && first.FirstMove != swapped.FirstMove,
            "An equal-CURRENT/HOLD transposition discarded a distinct authoritative action.");
        var step = first.Construction.Steps[0];
        var boundary = new AuthoritativeSearchLock(fixture.Request.InitialBoard, firstNode.State.Board,
            step.Pose.Piece, mask, PieceFlowHoldAction.None, step.Pose, 1, 10, 11, 7, 1000);
        var next = new GoalDirectedSearchRequest(firstNode.State.Board,
            new(CellKind.I, fixture.Request.PieceFlow.NextQueue.Skip(1).Append(CellKind.O),
                HoldKnowledge.KnownPiece, CellKind.I),
            fixture.Request.MovementRules, fixture.Request.SpinRules, fixture.Request.SearchOptions,
            knownEventAxisColumn: 8);
        Require(trie.TryMatch(boundary, next, ConstructionPolicy.StrictRelevant)?.Suffixes.Count == 2,
            "Exact state reuse failed to retain both positive continuations for new-root reverification.");
        Require(trie.TryMatch(boundary with { HoldAction = null }, next, ConstructionPolicy.StrictRelevant) is null,
            "Merged state identity incorrectly made an ambiguous HOLD boundary authoritative.");
    }

    private static void KeysAndAccounting()
    {
        var fixture = Fixture.Value;
        var trie = new VerifiedPlanTrie(fixture.Request, ConstructionPolicy.StrictRelevant);
        var key = trie.Root.State;
        foreach (var changed in new[]
        {
            key with { Board = key.Board.WithCell(9, 39) },
            key with { OriginalKnownQueue = key.OriginalKnownQueue + "extra" },
            key with { NextIndex = 1 }, key with { CurrentPiece = CellKind.T },
            key with { HeldPiece = CellKind.L }, key with { HoldKnowledge = HoldKnowledge.Unknown, HeldPiece = null },
            key with { HoldAvailable = false }, key with { LockedPieceCount = 1 },
            key with { Scope = new TSpinSearchOptions(MaxTotalPieces: 6) },
            key with { Rules = key.Rules with { Allow180 = false } },
            key with { Objective = SearchObjective.ExhaustiveInScope },
            key with { Policy = ConstructionPolicy.ExactOneParking },
        })
            Require(changed != key, "A changed complete-state field disappeared from canonical identity.");
        trie.Add(fixture.NoHold[0]);
        var snapshot = trie.Metrics;
        var bytes = trie.EstimatedMemoryBytes;
        trie.Add(fixture.NoHold[0]);
        Require(trie.Metrics == snapshot with { DuplicatePaths = 1 } &&
            snapshot.DuplicatePaths == 0 && trie.EstimatedMemoryBytes == bytes,
            "Duplicate paths allocated witnesses or mutated a previous metrics snapshot.");
        var noHeldRequest = new GoalDirectedSearchRequest(fixture.Request.InitialBoard,
            new(CellKind.I, fixture.Request.PieceFlow.NextQueue, HoldKnowledge.KnownEmpty),
            fixture.Request.MovementRules, fixture.Request.SpinRules, fixture.Request.SearchOptions);
        var reject = new VerifiedPlanTrie(noHeldRequest, ConstructionPolicy.StrictRelevant);
        var emptyMetrics = reject.Metrics;
        var emptyBytes = reject.EstimatedMemoryBytes;
        Throws<ArgumentException>(() => reject.Add(fixture.Swapped[0]));
        Require(reject.Metrics == emptyMetrics && reject.EstimatedMemoryBytes == emptyBytes &&
            reject.Root.ChildCount == 0 && reject.Root.TerminalSuffixes.Count == 0,
            "Failed replay partially admitted a node, suffix or counter.");
    }

    private static FixtureData CreateFixture()
    {
        var source = ProductionPatternCorpus.Create().Single(seed => seed.Id == "tsd-seven/d00/s3f/strict");
        var input = new PieceFlowInput(CellKind.I,
            source.Placements.Skip(1).Select(item => item.Piece).Append(CellKind.T), HoldKnowledge.KnownPiece, CellKind.I);
        var request = new GoalDirectedSearchRequest(source.Board, input, MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new(MaxTotalPieces: 7));
        var placements = source.Placements.Select(item => new PlacedPieceTemplate(
            new(item.OccurrenceIndex, item.Piece), item.Rotation, item.OriginX, item.OriginY)).ToArray();
        var cache = new SearchReachabilityCache(16L * 1024 * 1024);
        RankedTerminalPath[] Prove(PieceFlowHoldAction firstAction)
        {
            var plan = new PieceFlowPlan(source.Placements.Select((item, index) =>
                new PieceTurn(index, item.Piece, index == 0 ? firstAction : PieceFlowHoldAction.None))
                .Append(new(source.Placements.Count, CellKind.T, PieceFlowHoldAction.None)), source.Placements.Count);
            var goal = new PatternGoalBuilder().TryBuild(source.Board, source.Terminal, source.ClearRows,
                SearchBitboard.Empty, placements, plan, request.MovementRules, true, CancellationToken.None, out var reason);
            Require(goal is not null, $"The real DAG source goal was rejected: {reason}.");
            var proofs = new OrderedConstructionVerifier().Verify(source.Board, goal!, placements, plan,
                request.MovementRules, request.SpinRules, cache);
            var paths = proofs.Constructions.Select(proof => new OrderedParityEvaluator().Evaluate(proof))
                .OrderBy(path => path.GameplayPathKey, StringComparer.Ordinal).ToArray();
            Require(paths.Length >= 2, "The real DAG source did not produce multiple proved first moves.");
            TwoPieceExactOracle.VerifyAll(request, paths, 7);
            return paths;
        }
        return new(request, Prove(PieceFlowHoldAction.None), Prove(PieceFlowHoldAction.SwapKnownPiece));
    }

    private static VerifiedPlanNode Follow(VerifiedPlanTrie trie, RankedTerminalPath path, int count)
    {
        var node = trie.Root;
        foreach (var step in path.Construction.Steps.Take(count)) node = node.Children[Move(step)];
        return node;
    }
    private static VerifiedMoveKey Move(OrderedPlacementStep step) => new(step.Pose.Piece, step.HoldAction,
        step.Template!.Mask, step.Pose.Rotation, step.Pose.OriginX, step.Pose.OriginY);
    private static HashSet<VerifiedPlanNode> Nodes(VerifiedPlanNode root)
    {
        var result = new HashSet<VerifiedPlanNode>();
        var pending = new Stack<VerifiedPlanNode>();
        pending.Push(root);
        while (pending.TryPop(out var node))
            if (result.Add(node)) foreach (var child in node.Children.Values) pending.Push(child);
        return result;
    }
    private sealed record FixtureData(GoalDirectedSearchRequest Request, RankedTerminalPath[] NoHold, RankedTerminalPath[] Swapped);
    private static void Require(bool condition, string reason) { if (!condition) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
