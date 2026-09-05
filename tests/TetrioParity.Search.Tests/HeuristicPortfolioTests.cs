using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Heuristics;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Ranking;
using TetrioParity.Search.Reachability;
using TetrioParity.Search.Structural;

internal static class HeuristicPortfolioTests
{
    public static void Register(Action<string, Action> run)
    {
        run("heuristic seed is stable and covers board flow rules and salt", StableRootSeed);
        run("heuristic restart output is invariant under arbitrary state slices", SliceDeterminism);
        run("heuristic portfolio publishes only real exact HOLD constructions", RealExactHoldCandidate);
        run("heuristic resource exhaustion remains explicitly provisional", ResourceDropIsProvisional);
        run("heuristic duplicate paths add evidence without parity reevaluation", SharedGameplayDedup);
    }

    private static HeuristicPortfolioOptions SmallOptions => new(
        MaxPlansPerDepth: 1,
        MaxRestartsPerLane: 2,
        GoalLookaheadSteps: 48,
        GoalReservoirSize: 4,
        GoalsPerRestart: 2,
        MaxActiveFrontiers: 3,
        StructuralStatesPerRestart: 128,
        StructuralResultsPerRestart: 4,
        OrderedVerificationsPerRestart: 4,
        FrontierStateQuantum: 7);

    private static HeuristicPortfolioOptions PositiveOptions => new(
        MaxPlansPerDepth: 1,
        MaxRestartsPerLane: 6,
        GoalLookaheadSteps: 192,
        GoalReservoirSize: 24,
        GoalsPerRestart: 8,
        MaxActiveFrontiers: 6,
        StructuralStatesPerRestart: 2_048,
        StructuralResultsPerRestart: 32,
        OrderedVerificationsPerRestart: 32,
        FrontierStateQuantum: 128);

    private static void StableRootSeed()
    {
        var request = SearchRerootTests.Request();
        var flow = SingleActualPlan(request);
        using var first = Create(request, flow, SmallOptions);
        using var second = Create(request, flow, SmallOptions);
        Require(first.RootSeed == second.RootSeed && first.RootSeed != 0,
            "Equivalent root content did not produce one stable seed.");

        var equivalentMovement = new MovementRuleProfile(
            SrsKickProvider.TetrioSrsPlusProfileId,
            new SrsKickProvider(SrsKickVariant.SrsPlus),
            allow180: true,
            supportsTetrioSpinRecognition: true);
        var equivalent = RequestLike(request, movement: equivalentMovement);
        using var equivalentWork = Create(equivalent, flow, SmallOptions);
        Require(equivalentWork.RootSeed == first.RootSeed,
            "Provider object identity leaked into the stable seed.");

        var changedBoard = RequestLike(
            request,
            board: request.InitialBoard.WithCell(9, 39));
        using var boardWork = Create(changedBoard, flow, SmallOptions);
        Require(boardWork.RootSeed != first.RootSeed,
            "A changed full-board cell did not change the root seed.");

        var changedRules = RequestLike(
            request,
            movement: MovementRuleProfile.TetrioSrs);
        using var rulesWork = Create(changedRules, flow, SmallOptions);
        Require(rulesWork.RootSeed != first.RootSeed,
            "A different kick profile/table did not change the root seed.");

        using var saltWork = Create(
            request,
            flow,
            SmallOptions with { SeedSalt = 0x1234UL });
        Require(saltWork.RootSeed != first.RootSeed,
            "The explicit restart salt did not change the root seed.");
    }

    private static void SliceDeterminism()
    {
        var request = SearchRerootTests.Request();
        var flow = SingleActualPlan(request);
        using var unit = Create(request, flow, SmallOptions);
        using var varied = Create(request, flow, SmallOptions);
        var unitResult = Drain(
            unit,
            static _ => new SearchSliceBudget(
                TimeSpan.FromSeconds(2),
                1,
                1,
                1));
        var statePattern = new long[] { 11, 2, 19, 1, 7 };
        var variedResult = Drain(
            varied,
            index => new SearchSliceBudget(
                TimeSpan.FromSeconds(2),
                statePattern[index % statePattern.Length],
                3,
                2));
        Require(unit.RootSeed == varied.RootSeed,
            "Identical requests changed seed between slice schedules.");
        Require(unitResult.Pool.Count > 0,
            "Slice determinism compared two empty heuristic result sets.");
        Require(Keys(unitResult.Pool).SequenceEqual(Keys(variedResult.Pool)),
            "Arbitrary state slicing changed the heuristic gameplay set.");
        Require(
            ComparableMetrics(unit.Metrics) == ComparableMetrics(varied.Metrics),
            "Arbitrary state slicing changed deterministic work counters.");
    }

    private static void RealExactHoldCandidate()
    {
        var request = SearchRerootTests.Request();
        var flow = SingleActualPlan(request);
        var actualPlan = flow.Plans.Single();
        Require(
            actualPlan.Turns[^1].HoldAction != PieceFlowHoldAction.None,
            "The real fixture does not exercise actual HOLD flow.");
        using var work = Create(request, flow, PositiveOptions);
        var result = Drain(
            work,
            static _ => new SearchSliceBudget(
                TimeSpan.FromSeconds(2),
                512,
                16,
                16));
        Require(result.Pool.Count > 0,
            "The real Core thin-well fixture produced no heuristic candidate.");
        Require(
            result.Pool.Paths.All(path =>
                path.VerificationStatus ==
                    CandidateVerificationStatus.FullyVerified &&
                path.Provenance.GeneratorKind ==
                    CandidateGeneratorKind.HeuristicPortfolio &&
                path.Provenance.ConstructionPolicy ==
                    ConstructionPolicy.StrictRelevant &&
                path.Provenance.Seed == work.RootSeed),
            "A heuristic result bypassed exact proof or lost provenance.");
        Require(
            result.Pool.Paths.Any(path =>
                path.Construction.Steps[^1].HoldAction ==
                    actualPlan.Turns[^1].HoldAction &&
                path.Construction.Steps[^1].UsesHold),
            "The heuristic lane did not preserve the actual held-T action.");
        Require(
            work.Metrics is
            {
                ExactVerifiedCandidates: > 0,
                OrderedCalls: > 0,
                NewVerifiedPaths: > 0,
                IsProvisional: true,
            },
            "The positive result was not charged through exact ordered verification.");
        Require(
            work.GeneratorMetrics.All(metric =>
                metric.GeneratorKind ==
                CandidateGeneratorKind.HeuristicPortfolio),
            "Generator metrics lost heuristic provenance.");
    }

    private static void ResourceDropIsProvisional()
    {
        var request = SearchRerootTests.Request(maximum: 7);
        var flow = new PieceFlowAnalyzer().Analyze(request.PieceFlow, 7);
        var options = new HeuristicPortfolioOptions(
            MaxPlansPerDepth: 1,
            MaxRestartsPerLane: 1,
            GoalLookaheadSteps: 1,
            GoalReservoirSize: 1,
            GoalsPerRestart: 1,
            MaxActiveFrontiers: 1,
            StructuralStatesPerRestart: 1,
            StructuralResultsPerRestart: 1,
            OrderedVerificationsPerRestart: 1,
            FrontierStateQuantum: 1);
        using var work = Create(request, flow, options);
        _ = Drain(
            work,
            static _ => new SearchSliceBudget(
                TimeSpan.FromSeconds(2),
                1,
                1,
                1));
        Require(
            work.Metrics is
            {
                IsExhausted: true,
                IsProvisional: true,
                GoalEnumerationFrontiersDropped: > 0,
                Status: "Exhausted",
            },
            "Bounded restart truncation was not exposed as provisional resource loss.");
        Require(
            work.GeneratorMetrics
                .Select(metric => metric.TotalPieceCount)
                .Distinct()
                .Count() > 1,
            "One shallow depth starved every other available depth.");
    }

    private static void SharedGameplayDedup()
    {
        var request = SearchRerootTests.Request();
        var flow = SingleActualPlan(request);
        using var first = Create(request, flow, PositiveOptions);
        var firstResult = Drain(
            first,
            static _ => new SearchSliceBudget(
                TimeSpan.FromSeconds(2),
                512,
                16,
                16));
        Require(firstResult.Pool.Count > 0,
            "The dedup fixture produced no first exact path.");
        var beforeKeys = Keys(firstResult.Pool);
        var callbackCount = firstResult.Callbacks.Count;

        using var duplicate = Create(request, flow, PositiveOptions);
        var duplicateResult = Drain(
            duplicate,
            static _ => new SearchSliceBudget(
                TimeSpan.FromSeconds(2),
                37,
                5,
                3),
            firstResult.Pool,
            firstResult.Evaluated,
            firstResult.Callbacks);
        Require(
            duplicate.Metrics.DuplicateGameplayPaths > 0 &&
            duplicate.Metrics.ExactVerifiedCandidates > 0 &&
            duplicate.Metrics.NewVerifiedPaths == 0,
            "A duplicate exact path was parity-evaluated a second time.");
        Require(
            callbackCount == duplicateResult.Callbacks.Count &&
            beforeKeys.SequenceEqual(Keys(duplicateResult.Pool)),
            "Duplicate provenance changed the gameplay set or fired a new-path callback.");
    }

    private static HeuristicPortfolioWork Create(
        GoalDirectedSearchRequest request,
        PieceFlowAnalysis flow,
        HeuristicPortfolioOptions options) =>
        new(
            request,
            flow,
            options,
            new SearchReachabilityCache(32L * 1024 * 1024),
            new PlacementCatalogCache(32L * 1024 * 1024));

    private static PieceFlowAnalysis SingleActualPlan(
        GoalDirectedSearchRequest request)
    {
        var analysis = new PieceFlowAnalyzer().Analyze(
            request.PieceFlow,
            request.SearchOptions.MaxTotalPieces);
        var plan = analysis.Plans.FirstOrDefault(plan =>
            plan.TotalPieceCount == 2 &&
            plan.Turns[0].Piece == CellKind.L &&
            plan.Turns[^1].Piece == CellKind.T &&
            plan.Turns[^1].HoldAction != PieceFlowHoldAction.None)
            ?? throw new InvalidOperationException(
                "The fixture has no actual L then held-T flow plan.");
        return new PieceFlowAnalysis(
            [plan],
            PieceFlowAnalysisStatus.Complete);
    }

    private static GoalDirectedSearchRequest RequestLike(
        GoalDirectedSearchRequest source,
        SearchBoard? board = null,
        MovementRuleProfile? movement = null,
        SpinRuleProfile? spin = null) =>
        new(
            board ?? source.InitialBoard,
            source.PieceFlow,
            movement ?? source.MovementRules,
            spin ?? source.SpinRules,
            source.SearchOptions,
            source.TopKOptions,
            source.StructuralBudget,
            source.KnownEventAxisColumn,
            source.TimeLimit,
            source.Objective);

    private static DrainResult Drain(
        HeuristicPortfolioWork work,
        Func<int, SearchSliceBudget> budget,
        CandidatePool? pool = null,
        HashSet<string>? evaluated = null,
        List<RankedTerminalPath>? callbacks = null)
    {
        pool ??= new CandidatePool();
        evaluated ??= new HashSet<string>(StringComparer.Ordinal);
        callbacks ??= [];
        var iteration = 0;
        while (!work.IsExhausted && iteration < 50_000)
        {
            work.Advance(
                budget(iteration),
                pool,
                evaluated,
                callbacks.Add,
                CancellationToken.None);
            iteration++;
        }
        Require(work.IsExhausted,
            "The bounded heuristic work did not reach operational exhaustion.");
        return new DrainResult(pool, evaluated, callbacks);
    }

    private static string[] Keys(CandidatePool pool) =>
        pool.Entries
            .Select(entry => entry.Path.GameplayPathKey)
            .Order(StringComparer.Ordinal)
            .ToArray();

    private static HeuristicPortfolioMetrics ComparableMetrics(
        HeuristicPortfolioMetrics metrics) =>
        metrics with { EstimatedResidentBytes = 0 };

    private static void Require(bool value, string reason)
    {
        if (!value) throw new InvalidOperationException(reason);
    }

    private sealed record DrainResult(
        CandidatePool Pool,
        HashSet<string> Evaluated,
        List<RankedTerminalPath> Callbacks);
}
