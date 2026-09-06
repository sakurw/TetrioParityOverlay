using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.Patterns;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;

internal static class OrderedPrefixKernelTests
{
    internal static void Register(Action<string, Action> run)
    {
        run("ordered prefixes supply missing suffix-kernel support for real seven-piece TSD and TST", MissingSupport);
        run("three legal prefix locks join a smaller remaining terminal kernel", ThreePrefix);
        run("prefix-kernel full-root proofs preserve actual empty and occupied HOLD transactions", HoldLineage);
        run("prefix-kernel stored geometry cannot bypass current-board spawn or unknown CURRENT", RejectChangedRoot);
        run("prefix parking classification and remaining piece-flow are re-proved at the join", ParkingAndSuffixFlow);
        run("prefix-kernel one-step resumption preserves proofs counters and bounded provisional stops", ResumeAndLimits);
        run("prefix-kernel session owns a distinct generator quantum and independent diagnostics", SessionIntegration);
        run("real piece-flow analysis finds the deep suffix join within default auxiliary limits", RealFlowDefaults);
    }

    private static readonly MovementRuleProfile Movement = MovementRuleProfile.TetrioSrsPlus;
    private static readonly SpinRuleProfile Spin = SpinRuleProfile.TetrioAllMiniPlus;
    private static readonly OrderedPrefixKernelOptions TestOptions = new(MaximumPrefixDepth: 2,
        MaxWorkStates: 10_000_000, MaxJoinChecks: 2_000_000, MaxEstimatedFrontierBytes: 64L * 1024 * 1024);

    private static void MissingSupport()
    {
        foreach (var name in new[] { "tsd-seven", "tst-seven" })
        {
            var fixture = Fixture(name, 2);
            var request = Request(fixture.Full);
            var flow = ExactPlan(fixture.Full);
            // The DB intentionally contains ONLY a smaller suffix kernel.
            // A full-pattern multiset match cannot find the seven-piece path.
            using (var original = new PatternCandidateWork(request, flow, ConstructionPolicy.StrictRelevant,
                Load(fixture.Database), new SearchReachabilityCache(16L * 1024 * 1024)))
            {
                var pool = new CandidatePool();
                original.Advance(new(TimeSpan.FromSeconds(5), 100_000, 100, 100), pool, new HashSet<string>(), _ => { }, CancellationToken.None);
                Require(original.IsComplete && pool.Count == 0 && original.MatchedEmbeddings == 0,
                    "The fixture must require forward-prefix support, not a full-pattern lookup.");
            }
            var result = Run(request, flow, fixture.Database);
            Require(result.Paths.Count > 0 && result.Metrics.PrefixStates > 0 && result.Metrics.KernelMatches > 0 &&
                result.Metrics.BidirectionalJoins > 0 && result.Metrics.OrderedCalls > 0,
                $"No genuinely bidirectional proof for {name}: {result.Metrics}.");
            Require(result.Paths.All(path => path.Construction.ActualTotalPieceCount == 7 &&
                path.Construction.ActualClearCount == fixture.Full.ClearRows.Count &&
                path.Provenance.GeneratorKind == CandidateGeneratorKind.OrderedPrefixKernel &&
                path.Provenance.PatternId is not null), "A kernel proof was relabeled or escaped its lane scope.");
            TwoPieceExactOracle.VerifyAll(request, result.Paths, expectedTotalPieces: 7);
            Console.WriteLine($"INFO prefix-kernel {name}: paths={result.Paths.Count}, prefix={result.Metrics.PrefixStates}, " +
                $"joins={result.Metrics.BidirectionalJoins}, states={result.Metrics.States}, ordered={result.Metrics.OrderedCalls}");
        }
    }

    private static void ThreePrefix()
    {
        var fixture = Fixture("tsd-seven", 3);
        var request = Request(fixture.Full);
        var result = Run(request, ExactPlan(fixture.Full), fixture.Database, TestOptions with { MaximumPrefixDepth = 3 });
        Require(result.Paths.Count > 0 && result.Metrics.IsProvisional && result.Metrics.PrefixStates > 3,
            $"The three-prefix kernel never joined: {result.Metrics}.");
        TwoPieceExactOracle.VerifyAll(request, result.Paths, 7);
    }

    private static void HoldLineage()
    {
        var fixture = Fixture("tsd-seven", 2);
        foreach (var action in new[] { PieceFlowHoldAction.SwapKnownPiece, PieceFlowHoldAction.StoreCurrentAndTakeNext })
        {
            var pieces = fixture.Full.Placements.Select(placement => placement.Piece).Append(CellKind.T).ToArray();
            var input = action == PieceFlowHoldAction.SwapKnownPiece
                ? new PieceFlowInput(CellKind.O, pieces.Skip(1), HoldKnowledge.KnownPiece, CellKind.I)
                : new PieceFlowInput(CellKind.O, pieces, HoldKnowledge.KnownEmpty);
            var request = Request(fixture.Full, input: input);
            var result = Run(request, ExactPlan(fixture.Full, action), fixture.Database);
            Require(result.Paths.Count > 0 && result.Paths.All(path => path.Construction.Steps[0].HoldAction == action),
                "Prefix join lost the actual first-turn HOLD action.");
            TwoPieceExactOracle.VerifyAll(request, result.Paths, 7);
        }
        var blockedHold = new PieceFlowInput(CellKind.O, fixture.Full.Placements.Skip(1).Select(p => p.Piece).Append(CellKind.T),
            HoldKnowledge.KnownPiece, CellKind.I, holdAvailable: false);
        var rejected = Run(Request(fixture.Full, input: blockedHold),
            ExactPlan(fixture.Full, PieceFlowHoldAction.SwapKnownPiece), fixture.Database);
        Require(rejected.Paths.Count == 0 && rejected.Metrics.PieceFlowRejects > 0,
            "An unavailable HOLD action was treated as an actual prefix transition.");
    }

    private static void RejectChangedRoot()
    {
        var fixture = Fixture("tsd-seven", 2);
        var spawn = TetrominoGeometry.GetAbsoluteCells(CellKind.I, RotationState.Spawn,
            TetrominoGeometry.SpawnX, TetrominoGeometry.SpawnY)[0];
        var blocked = Run(Request(fixture.Full, board: fixture.Full.Board.WithCell(spawn.X, spawn.Y)),
            ExactPlan(fixture.Full), fixture.Database);
        Require(blocked.Paths.Count == 0 && blocked.Metrics.KernelEmbeddings > 0,
            "A terminal kernel bypassed the actual root spawn obstruction.");
        var unknown = Run(Request(fixture.Full, input: new(null, [CellKind.I, CellKind.T], HoldKnowledge.Unknown)),
            ExactPlan(fixture.Full), fixture.Database);
        Require(unknown.Paths.Count == 0 && unknown.Metrics.Status == "UnknownCurrent",
            "Prefix discovery fabricated unknown CURRENT.");
    }

    private static void ResumeAndLimits()
    {
        var fixture = Fixture("tsd-seven", 2);
        var request = Request(fixture.Full);
        var flow = ExactPlan(fixture.Full);
        var oneStep = Run(request, flow, fixture.Database, quantum: 1);
        var batched = Run(request, flow, fixture.Database, quantum: 10_000);
        Require(oneStep.Paths.Select(path => path.GameplayPathKey).Order().SequenceEqual(
                batched.Paths.Select(path => path.GameplayPathKey).Order()) &&
            oneStep.Metrics.States == batched.Metrics.States && oneStep.Metrics.JoinChecks == batched.Metrics.JoinChecks &&
            oneStep.Metrics.OrderedCalls == batched.Metrics.OrderedCalls && oneStep.Metrics.PrefixStates == batched.Metrics.PrefixStates,
            "A slice boundary lost prefix/join work or changed deterministic counters.");
        foreach (var options in new[] { TestOptions with { MaxWorkStates = 1 },
            TestOptions with { MaxJoinChecks = 1 }, TestOptions with { MaxEstimatedFrontierBytes = 1 } })
        {
            var limited = Run(request, flow, fixture.Database, options);
            Require(limited.Metrics.IsExhausted && limited.Metrics.IsProvisional &&
                limited.Metrics.Status is "WorkLimit" or "JoinLimit" or "FrontierMemoryLimit",
                "An auxiliary operational limit was called exact completion.");
        }
        using var work = new OrderedPrefixKernelSearch(request, flow, ConstructionPolicy.StrictRelevant,
            Load(fixture.Database), new SearchReachabilityCache(16L * 1024 * 1024), TestOptions);
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        Throws<OperationCanceledException>(() => work.Advance(new(TimeSpan.FromSeconds(1), 1, 1, 1),
            new(), new HashSet<string>(), _ => { }, cancelled.Token));
        Require(work.States == 0 && !work.IsExhausted, "Pre-cancellation consumed an unseen prefix or fabricated exhaustion.");
    }

    private static void ParkingAndSuffixFlow()
    {
        var initial = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("#######.##", "#####....#", ".........#"));
        var terminal = TetrominoGeometry.CreatePose(CellKind.T, RotationState.Reverse, 6, 0);
        var source = new PatternConstructionSeed("prefix-parking", initial,
            [new(0, CellKind.O, RotationState.Spawn, -1, 1, isParking: true),
             new(1, CellKind.Z, RotationState.Right, 4, 1)], terminal, [0, 1]);
        var ready = new SearchBoard(source.Placements.Aggregate(initial.Occupancy, (mask, placement) => mask | placement.Mask));
        var kernel = new PatternConstructionSeed("ready-after-prefix", ready, [], terminal, [0, 1]);
        var options = ProductionPatternDatabase.DefaultOptions();
        var compiled = new OfflinePatternGenerator().GenerateConstructions([kernel], options, Movement, Spin);
        Require(compiled.Templates.Count == 1, "Ready suffix kernel did not compile.");
        var database = ProductionPatternDatabase.Package([kernel], compiled, options, "prefix-parking-test");
        var request = Request(source);
        var strict = Run(request, ExactPlan(source), database);
        var allowed = Run(request, ExactPlan(source), database, policy: ConstructionPolicy.ExactOneParking);
        Require(strict.Paths.Count == 0 && strict.Metrics.GoalRejects > 0 && allowed.Paths.Count > 0 &&
            allowed.Paths.All(path => path.Provenance.ConstructionPolicy == ConstructionPolicy.ExactOneParking &&
                path.Construction.Steps.Count(step => step.IsParking) == 1),
            "A physically legal but irrelevant prefix bypassed strict scope or lost its exact parking proof.");
        TwoPieceExactOracle.VerifyAll(request, allowed.Paths, 3);

        var fixture = Fixture("tsd-seven", 2);
        var reordered = Request(fixture.Full, input: new(CellKind.I,
            [CellKind.I, CellKind.I, CellKind.L, CellKind.J, CellKind.Z, CellKind.T], holdAvailable: false));
        var rejected = Run(reordered, ExactPlan(fixture.Full), fixture.Database);
        Require(rejected.Paths.Count == 0 && rejected.Metrics.KernelMatches > 0 && rejected.Metrics.PieceFlowRejects > 0,
            "The join checked only a multiset and ignored the actual remaining NEXT order.");
    }

    private static void SessionIntegration()
    {
        var fixture = Fixture("tsd-seven", 2);
        var request = Request(fixture.Full);
        var path = Path.Combine(Path.GetTempPath(), $"prefix-kernel-test-{Guid.NewGuid():N}.tspdb");
        try
        {
            PatternDatabaseEditor.Save(fixture.Database, path);
            var options = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
            { EnableOrderedPrefixKernel = true, EnablePatternDatabase = true, PatternDatabasePath = path,
                PrefixKernelOptions = TestOptions, CumulativeCpuLimit = TimeSpan.FromSeconds(30),
                CumulativeStateLimit = 2_000_000, CumulativeOrderedLimit = 100_000 };
            using var session = new PersistentTSpinSearchSession(request, options);
            PersistentSearchSnapshot? snapshot = null;
            for (var slice = 0; session.CanContinue && slice < 300; slice++)
            {
                snapshot = session.Advance(new(TimeSpan.FromMilliseconds(25), 1, 4, 4));
                if (snapshot.Metrics.PrefixKernel.KernelEmbeddings > 0 && snapshot.Metrics.PrefixKernel.PrefixStates > 0) break;
            }
            Require(snapshot is not null && snapshot.Metrics.PrefixKernel.PrefixStates > 0 &&
                snapshot.Metrics.GeneratorSchedule.Any(generator => generator.GeneratorKind == CandidateGeneratorKind.OrderedPrefixKernel &&
                    generator.Quanta > 0 && generator.States > 0) &&
                snapshot.Metrics.Generators.Any(generator => generator.GeneratorKind == CandidateGeneratorKind.OrderedPrefixKernel),
                "Prefix/kernel work was hidden inside another generator or starved across one-state slices.");
            Require(snapshot!.Metrics.PrefixKernel.IsProvisional && snapshot.Result.CoverageStatus is not
                (SearchCoverageStatus.CertifiedBest or SearchCoverageStatus.CertifiedTopK or SearchCoverageStatus.CompleteInScope),
                "A partial prefix or finite DB was promoted to a complete runtime proof.");
        }
        finally { File.Delete(path); }
    }

    private static void RealFlowDefaults()
    {
        var fixture = Fixture("tsd-seven", 2);
        var request = Request(fixture.Full);
        var flow = new PieceFlowAnalyzer().Analyze(request.PieceFlow, 7);
        var result = Run(request, flow, fixture.Database, new OrderedPrefixKernelOptions());
        Require(flow.Plans.Count > 1 && result.Paths.Count > 0 && result.Metrics.IsProvisional,
            $"The real piece-flow portfolio did not discover the suffix join within default lane limits: {result.Metrics}.");
        TwoPieceExactOracle.VerifyAll(request, result.Paths, 7);
        Console.WriteLine($"INFO real-flow prefix: plans={flow.Plans.Count}, paths={result.Paths.Count}, " +
            $"states={result.Metrics.States}, stop={result.Metrics.Status}");
    }

    internal static RunResult Run(GoalDirectedSearchRequest request, PieceFlowAnalysis flow, PatternDatabase database,
        OrderedPrefixKernelOptions? options = null, long quantum = 10_000,
        ConstructionPolicy policy = ConstructionPolicy.StrictRelevant)
    {
        using var work = new OrderedPrefixKernelSearch(request, flow, policy,
            Load(database), new SearchReachabilityCache(16L * 1024 * 1024), options ?? TestOptions);
        var pool = new CandidatePool();
        var seen = new HashSet<string>();
        var paths = new List<RankedTerminalPath>();
        for (var slice = 0; slice < 200_000 && !work.IsExhausted; slice++)
            work.Advance(new(TimeSpan.FromSeconds(2), quantum, 100, 100), pool, seen, paths.Add, CancellationToken.None);
        Require(work.IsExhausted, "Finite prefix fixture failed to exhaust or hit its explicit operational limit.");
        return new(paths, work.Metrics);
    }

    internal static FixtureData Fixture(string name, int prefix)
    {
        var corpus = ProductionPatternCorpus.Create();
        var full = corpus.Single(seed => seed.Id == $"{name}/d00/s3f/strict");
        var suffix = corpus.Single(seed => seed.Id == $"{name}/d00/s{(63 & ~((1 << prefix) - 1)):x2}/strict");
        var options = ProductionPatternDatabase.DefaultOptions();
        var result = new OfflinePatternGenerator().GenerateConstructions([suffix], options, Movement, Spin);
        Require(result.PatternScopeComplete && result.Templates.Count == 1, $"Suffix source did not compile: {suffix.Id}.");
        return new(full, ProductionPatternDatabase.Package([suffix], result, options, "prefix-kernel-tests"));
    }
    private static PieceFlowAnalysis ExactPlan(PatternConstructionSeed seed, PieceFlowHoldAction first = PieceFlowHoldAction.None) =>
        new([new PieceFlowPlan(seed.Placements.Select((placement, index) =>
            new PieceTurn(index, placement.Piece, index == 0 ? first : PieceFlowHoldAction.None))
            .Append(new(seed.Placements.Count, CellKind.T, PieceFlowHoldAction.None)), seed.Placements.Count)], PieceFlowAnalysisStatus.Complete);
    private static GoalDirectedSearchRequest Request(PatternConstructionSeed seed, SearchBoard? board = null, PieceFlowInput? input = null) =>
        new(board ?? seed.Board, input ?? new(seed.Placements[0].Piece,
            seed.Placements.Skip(1).Select(placement => placement.Piece).Append(CellKind.T), holdAvailable: false),
            Movement, Spin, new(MaxTotalPieces: seed.TotalPieceCount));
    private static PatternDatabaseLoadResult Load(PatternDatabase database) => new(new(database), "Loaded", null, TimeSpan.Zero);
    internal sealed record FixtureData(PatternConstructionSeed Full, PatternDatabase Database);
    internal sealed record RunResult(IReadOnlyList<RankedTerminalPath> Paths, OrderedPrefixKernelMetrics Metrics);
    private static void Require(bool value, string reason) { if (!value) throw new InvalidOperationException(reason); }
    private static void Throws<T>(Action action) where T : Exception
    { try { action(); } catch (T) { return; } throw new InvalidOperationException($"Expected {typeof(T).Name}."); }
}
