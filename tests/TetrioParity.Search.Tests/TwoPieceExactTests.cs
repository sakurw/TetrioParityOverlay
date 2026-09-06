using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Core.ParityTracking;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Ordering;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;

internal static class TwoPieceExactTests
{
    internal static void Register(Action<string, Action> run)
    {
        foreach (var scenario in AnytimeBenchmarkCorpus.Create())
            run($"two-piece exact matches independent Core finite oracle: {scenario.Id}", () =>
                Compare(Request(scenario.Board, scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario))));
        foreach (var piece in new[] { CellKind.I, CellKind.J, CellKind.L, CellKind.O, CellKind.S, CellKind.T, CellKind.Z })
        foreach (var allow180 in new[] { false, true })
            run($"two-piece exact all setup kinds and movement scopes: {piece}, 180={allow180}", () =>
                Compare(Request(Scenario("one-parking").Board,
                    new PieceFlowInput(piece, [CellKind.T, CellKind.I], holdAvailable: false), Movement(allow180))));
        run("two-piece exact retains rare kicked TST and non-relevant one-parking TSD", RareAndParking);
        run("two-piece exact preserves every HOLD supply, repeated pieces and availability", HoldLineage);
        run("two-piece exact rejects all intermediate clears including setup T-spins", RejectIntermediateClear);
        run("two-piece exact resumes one work item at a time without frontier loss", BudgetResume);
        run("two-piece exact cancellation retries the unfinished Core BFS", CancelResume);
        run("two-piece exact interrupted candidate callback cannot skip a path", CallbackResume);
        run("two-piece exact callback cancellation preserves committed stage counters", CallbackCounterResume);
        run("two-piece exact separates exhausted known plans from unknown flow scope", UnknownScope);
    }

    private static void Compare(GoalDirectedSearchRequest request)
    {
        var expected = TwoPieceExactOracle.Enumerate(request);
        var (layer, actual) = Complete(request);
        AssertSame(expected, actual);
        Require(layer.IsComplete && layer.CompletedPlans == layer.PlanCount, "Known two-piece frontier did not exhaust.");
        Require(layer.EmittedCandidates == actual.Count && layer.ParityEvaluated == actual.Count &&
            layer.ExactParityCandidates == actual.Values.Count(path => path.Parity.Certainty == ParityEvaluationCertainty.ExactAffine),
            "Two-piece candidate/parity diagnostics did not reflect actual work.");
        Require(layer.ExactParityCandidates <= layer.EmittedCandidates && layer.ClearValid <= layer.SpinValid &&
            layer.SpinValid <= layer.RotationEnded && layer.RotationEnded <= layer.TerminalLocks,
            "Stage counters do not preserve their measured subset relationship.");
        TwoPieceExactOracle.VerifyAll(request, actual.Values);
        var trie = new VerifiedPlanTrie(request, ConstructionPolicy.ExactOneParking);
        foreach (var path in actual.Values)
        {
            Require(path.Provenance == CandidateProvenance.TwoPieceExact && !path.Provenance.IsHeuristic,
                "A two-piece exact path lost its finite non-heuristic provenance.");
            trie.Add(path);
        }
        Require(trie.PathCount == actual.Count, "An exact path could not enter the original-root verified plan graph.");
    }

    private static void RareAndParking()
    {
        var rare = Scenario("rare-tst");
        var (_, rarePaths) = Complete(Request(rare.Board, rare.Flow));
        var expectedSetup = SearchBitboard.Empty.WithCell(3, 8).WithCell(4, 8).WithCell(3, 9).WithCell(4, 9);
        Require(rarePaths.Values.Any(path => path.Construction.ActualClearCount == 3 &&
            path.Construction.TerminalPose.Rotation == RotationState.Right &&
            path.Construction.TerminalPose.OriginX == 3 && path.Construction.TerminalPose.OriginY == 4 &&
            TwoPieceExactOracle.Mask(path.Construction.Steps[0].Pose) == expectedSetup),
            "The O-overhang/SRS-kicked rare TST was lost to structural sampling.");

        var parking = Scenario("one-parking");
        var (_, parkingPaths) = Complete(Request(parking.Board, parking.Flow));
        var initial = parking.Board.ToBoardSnapshot();
        var beforeLocks = new ReachableLockEnumerator().Enumerate(initial, CellKind.T, MovementRuleProfile.TetrioSrsPlus);
        var spin = new TSpinRuleEvaluator();
        var simulator = new LockedPlacementSimulator();
        var containsParking = parkingPaths.Values.Any(path =>
        {
            if (path.Construction.ActualClearCount != 2) return false;
            var terminal = path.Construction.TerminalPose;
            var original = beforeLocks.Locks.SingleOrDefault(item => item.Pose.Rotation == terminal.Rotation &&
                item.Pose.OriginX == terminal.OriginX && item.Pose.OriginY == terminal.OriginY);
            if (original is null || !original.RotationEndEdges.Any(edge => spin.Evaluate(
                    new TSpinEvaluationRequest(initial, terminal, true, SpinRuleProfile.TetrioAllMiniPlus,
                        edge.KickEvidence)).IsSpin)) return false;
            var withoutSetup = simulator.Simulate(initial, CellKind.T,
                terminal.Cells.Select(cell => new GridPoint(cell.X, cell.Y)).ToArray());
            return withoutSetup.IsValid && withoutSetup.ClearedRows.SequenceEqual(path.Construction.Simulation.ClearedRows);
        });
        Require(containsParking, "An obligatory but geometrically irrelevant setup O lost the ready TSD.");
    }

    private static void HoldLineage()
    {
        var board = Scenario("one-parking").Board;
        var flows = new[]
        {
            new PieceFlowInput(CellKind.O, [CellKind.T, CellKind.I], holdAvailable: false),
            new PieceFlowInput(CellKind.I, [CellKind.T, CellKind.Z], HoldKnowledge.KnownPiece, CellKind.O),
            new PieceFlowInput(CellKind.O, [CellKind.I, CellKind.J], HoldKnowledge.KnownPiece, CellKind.T),
            new PieceFlowInput(CellKind.I, [CellKind.O, CellKind.T, CellKind.Z]),
            new PieceFlowInput(CellKind.O, [CellKind.I, CellKind.T, CellKind.Z], holdAvailable: false),
            new PieceFlowInput(CellKind.T, [CellKind.T, CellKind.I], HoldKnowledge.KnownPiece, CellKind.T),
        };
        var observed = new HashSet<(int Turn, PieceFlowHoldAction Action)>();
        var repeated = false;
        foreach (var flow in flows)
        {
            var request = Request(board, flow);
            var (layer, paths) = Complete(request);
            AssertSame(TwoPieceExactOracle.Enumerate(request), paths);
            TwoPieceExactOracle.VerifyAll(request, paths.Values);
            Require(paths.Count > 0, "A declared HOLD source fixture produced no legal TSD route.");
            foreach (var path in paths.Values)
            {
                foreach (var step in path.Construction.Steps) observed.Add((step.TurnIndex, step.HoldAction));
                repeated |= path.Construction.Steps[0].Pose.Piece == CellKind.T && path.Construction.Steps[1].Pose.Piece == CellKind.T;
                if (!flow.HoldAvailable) Require(!path.Construction.Steps[0].UsesHold,
                    "An unavailable initial HOLD entered the exact lane.");
            }
            if (flow.CurrentPiece == CellKind.T) Require(layer.CacheHits > 0,
                "Repeated-piece/HOLD-equivalent boards did not reuse the shared exact movement results.");
        }
        foreach (var turn in new[] { 0, 1 })
        foreach (var action in Enum.GetValues<PieceFlowHoldAction>())
            Require(observed.Contains((turn, action)), $"Missing actual HOLD source: turn {turn}, {action}.");
        Require(repeated, "Repeat T was confused with an already consumed piece.");
    }

    private static void RejectIntermediateClear()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####..####"));
        var request = Request(board, new PieceFlowInput(CellKind.O, [CellKind.T, CellKind.I], holdAvailable: false));
        var (layer, paths) = Complete(request);
        Require(layer.IntermediateClearPrunes > 0, "A clearing setup O was not explicitly rejected.");
        AssertSame(TwoPieceExactOracle.Enumerate(request), paths);
        TwoPieceExactOracle.VerifyAll(request, paths.Values);

        var current = Scenario("current-t-immediate");
        request = Request(current.Board, new PieceFlowInput(CellKind.T, [CellKind.T, CellKind.I], holdAvailable: false));
        (layer, paths) = Complete(request);
        Require(layer.IntermediateClearPrunes > 0, "A one-piece setup T-spin was continued as a two-piece prefix.");
        AssertSame(TwoPieceExactOracle.Enumerate(request), paths);
        TwoPieceExactOracle.VerifyAll(request, paths.Values);
    }

    private static void BudgetResume()
    {
        var scenario = Scenario("rare-tst");
        var request = Request(scenario.Board, scenario.Flow);
        var (unlimited, expected) = Complete(request);
        var layer = new TwoPieceExactLayer(request);
        var actual = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        var slice = new SearchSliceBudget(TimeSpan.FromSeconds(30), 1, 1, 1);
        layer.Advance(slice, path => actual.Add(path.GameplayPathKey, path));
        Require(layer.States == 1 && layer.ReachableStates > 1 && layer.ReachabilityCalls == 1 &&
            !layer.IsComplete && actual.Count == 0,
            "One logical work item did not retain a complete atomic Core BFS for continuation.");
        var slices = 1;
        while (!layer.IsComplete)
        {
            var states = layer.States;
            var ordered = layer.OrderedVerifications;
            var candidates = layer.EmittedCandidates;
            layer.Advance(slice, path => actual.Add(path.GameplayPathKey, path));
            Require(layer.States - states is > 0 and <= 1 && layer.OrderedVerifications - ordered <= 1 &&
                layer.EmittedCandidates - candidates <= 1, "A slice exceeded its logical work/candidate/query quantum.");
            Require(++slices < 100_000, "A retained two-piece frontier stopped making progress.");
        }
        AssertSame(expected, actual);
        Require(layer.States == unlimited.States && layer.ReachableStates == unlimited.ReachableStates &&
            layer.ReachabilityCalls == unlimited.ReachabilityCalls && layer.CompletedPlans == unlimited.CompletedPlans,
            "Slicing restarted or skipped completed search work.");
        var completedStates = layer.States;
        layer.Advance(slice, _ => throw new InvalidOperationException("Complete layer emitted another path."));
        Require(layer.States == completedStates, "A complete layer restarted on refresh.");
    }

    private static void CancelResume()
    {
        var scenario = Scenario("rare-tst");
        var request = Request(scenario.Board, scenario.Flow);
        using var cancellation = new CancellationTokenSource();
        var probe = new CancellingReachability(cancellation);
        var layer = new TwoPieceExactLayer(request, new SearchReachabilityCache(8L * 1024 * 1024), probe);
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        try
        {
            layer.Advance(SearchSliceBudget.Unlimited, path => paths.Add(path.GameplayPathKey, path), cancellation.Token);
            throw new InvalidOperationException("An interrupted Core BFS ignored cancellation.");
        }
        catch (OperationCanceledException) when (cancellation.IsCancellationRequested) { }
        Require(!layer.IsComplete && layer.CompletedPlans == 0 && layer.SetupLocks == 1 &&
            layer.OrderedVerifications == 0 && layer.ReachabilityCalls == 2,
            "Cancellation advanced the unfinished terminal query/plan cursor.");
        layer.Advance(SearchSliceBudget.Unlimited, path => paths.Add(path.GameplayPathKey, path));
        Require(layer.IsComplete, "A cancelled layer could not resume the retained finite scope.");
        AssertSame(TwoPieceExactOracle.Enumerate(request), paths);
        var states = layer.States;
        try { layer.Advance(SearchSliceBudget.Unlimited, _ => { }, cancellation.Token); }
        catch (OperationCanceledException) { }
        Require(layer.States == states, "A pre-cancelled call mutated a complete layer.");
    }

    private static void CallbackResume()
    {
        var scenario = Scenario("one-parking");
        var request = Request(scenario.Board, scenario.Flow);
        var layer = new TwoPieceExactLayer(request);
        string? interrupted = null;
        try
        {
            layer.Advance(SearchSliceBudget.Unlimited, path =>
            {
                interrupted = path.GameplayPathKey;
                throw new OperationCanceledException("Interrupted before the caller retained this path.");
            });
            throw new InvalidOperationException("The callback fixture produced no candidate.");
        }
        catch (OperationCanceledException) { }
        Require(interrupted is not null && layer.EmittedCandidates == 0 && !layer.IsComplete,
            "An interrupted callback committed an unpublished candidate.");
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        layer.Advance(SearchSliceBudget.Unlimited, path => paths.Add(path.GameplayPathKey, path));
        Require(paths.ContainsKey(interrupted!), "The candidate at the interruption boundary disappeared.");
        AssertSame(TwoPieceExactOracle.Enumerate(request), paths);
    }

    private static void UnknownScope()
    {
        var board = Scenario("one-parking").Board;
        var cases = new[]
        {
            (new PieceFlowInput(CellKind.O, [CellKind.T, CellKind.I], HoldKnowledge.Unknown), PieceFlowCompleteness.UnknownHold),
            (new PieceFlowInput(CellKind.O, [CellKind.T], holdAvailable: false), PieceFlowCompleteness.UnknownQueueSuffix),
            (new PieceFlowInput(null, [CellKind.T, CellKind.I]), PieceFlowCompleteness.UnknownCurrentPiece),
        };
        foreach (var (flow, reason) in cases)
        {
            var request = Request(board, flow);
            var (layer, paths) = Complete(request);
            Require(layer.IsComplete && layer.FlowAnalysis.Status == PieceFlowAnalysisStatus.Incomplete &&
                layer.FlowAnalysis.IncompleteReasons.Contains(reason),
                "Exhausting known plans falsely certified an unknown HOLD/current/queue suffix.");
            AssertSame(TwoPieceExactOracle.Enumerate(request), paths);
            TwoPieceExactOracle.VerifyAll(request, paths.Values);
            if (flow.CurrentPiece is null) Require(layer.ReachabilityCalls == 0 && paths.Count == 0,
                "Unknown CURRENT fabricated a two-lock plan.");
            else Require(paths.Count > 0, "Unknown alternative scope suppressed the independently known plan.");
        }
    }

    private static void CallbackCounterResume()
    {
        var scenario = Scenario("one-parking");
        var request = Request(scenario.Board, scenario.Flow);
        var (uninterrupted, expected) = Complete(request);
        var layer = new TwoPieceExactLayer(request);
        var slice = new SearchSliceBudget(TimeSpan.FromSeconds(30), 1, 1, 1);
        using var cancellation = new CancellationTokenSource();
        string? interrupted = null;
        for (var i = 0; i < 100_000 && interrupted is null && !layer.IsComplete; i++)
        {
            var before = CommittedCounters(layer);
            try
            {
                layer.Advance(slice, path =>
                {
                    interrupted = path.GameplayPathKey;
                    cancellation.Cancel();
                    cancellation.Token.ThrowIfCancellationRequested();
                }, cancellation.Token);
            }
            catch (OperationCanceledException) when (cancellation.IsCancellationRequested)
            {
                Require(CommittedCounters(layer).SequenceEqual(before),
                    "The unfinished terminal changed committed stage counters before its callback succeeded.");
            }
        }
        Require(interrupted is not null && !layer.IsComplete && layer.EmittedCandidates == 0,
            "The counter fixture did not interrupt delivery of an uncommitted candidate.");
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        layer.Advance(SearchSliceBudget.Unlimited, path => paths.Add(path.GameplayPathKey, path));
        AssertSame(expected, paths);
        Require(paths.ContainsKey(interrupted!), "Counter cancellation skipped the pending candidate.");
        Require(CommittedCounters(layer).SequenceEqual(CommittedCounters(uninterrupted)),
            "Resuming callback cancellation double-counted or lost committed exact-search work.");
    }

    private static long[] CommittedCounters(TwoPieceExactLayer layer) =>
    [
        layer.States, layer.SetupLocks, layer.InvalidSetupPrunes, layer.IntermediateClearPrunes,
        layer.TerminalLocks, layer.RotationEnded, layer.SpinValid, layer.SpinValidRoutes,
        layer.ClearValid, layer.ParityEvaluated, layer.ExactParityCandidates, layer.EmittedCandidates,
        layer.CompletedPlans, layer.OrderedVerifications, layer.DistinctFirstMoves,
    ];

    private static (TwoPieceExactLayer Layer, Dictionary<string, RankedTerminalPath> Paths) Complete(
        GoalDirectedSearchRequest request)
    {
        var layer = new TwoPieceExactLayer(request);
        var paths = new Dictionary<string, RankedTerminalPath>(StringComparer.Ordinal);
        layer.Advance(SearchSliceBudget.Unlimited, path => paths.Add(path.GameplayPathKey, path));
        Require(layer.IsComplete, "An unlimited known-scope layer did not complete.");
        return (layer, paths);
    }

    private static void AssertSame(IReadOnlyDictionary<string, RankedTerminalPath> expected,
        IReadOnlyDictionary<string, RankedTerminalPath> actual)
    {
        var missing = expected.Keys.Except(actual.Keys).Take(4).ToArray();
        var unexpected = actual.Keys.Except(expected.Keys).Take(4).ToArray();
        Require(missing.Length == 0 && unexpected.Length == 0,
            $"Core finite candidate sets differ: expected={expected.Count}, actual={actual.Count}; " +
            $"missing=[{string.Join("; ", missing)}]; unexpected=[{string.Join("; ", unexpected)}].");
        foreach (var (key, path) in expected)
        {
            Require(actual[key].Rank == path.Rank, $"Core post-spin rank differs: {key}.");
            Require(actual[key].Construction.Routes.Count == path.Construction.Routes.Count,
                $"Accepted final-rotation route set differs: {key}.");
        }
    }

    private static GoalDirectedSearchRequest Request(SearchBoard board, PieceFlowInput flow,
        MovementRuleProfile? movement = null) => new(board, flow, movement ?? MovementRuleProfile.TetrioSrsPlus,
            SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 2),
            structuralBudget: new(MaxVisitedStates: 1, MaxResults: 1));

    private static MovementRuleProfile Movement(bool allow180) => new(MovementRuleProfile.TetrioSrsPlus.Id,
        MovementRuleProfile.TetrioSrsPlus.KickProvider, allow180, supportsTetrioSpinRecognition: true);
    private static AnytimeScenario Scenario(string id) => AnytimeBenchmarkCorpus.Create().Single(item => item.Id == id);

    private sealed class CancellingReachability(CancellationTokenSource source) : ISearchReachableLockEnumerator
    {
        private readonly SearchBoardReachableLockEnumerator _inner = new();
        private int _calls;
        public ReachabilityEnumeration Enumerate(SearchBoard board, CellKind piece,
            MovementRuleProfile movementRules, CancellationToken cancellationToken = default)
        {
            if (++_calls == 2) source.Cancel();
            cancellationToken.ThrowIfCancellationRequested();
            return _inner.Enumerate(board, piece, movementRules, cancellationToken);
        }
    }

    private static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
