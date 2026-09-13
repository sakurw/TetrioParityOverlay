using TetrioParity.Core.Domain;
using TetrioParity.Core.Gameplay;
using TetrioParity.Search.Bitboards;
using TetrioParity.Search.Models;
using TetrioParity.Search.PieceFlow;
using TetrioParity.Search.Planning;
using TetrioParity.Search.Structural;

internal static class PersistentSessionTests
{
    public static void Register(Action<string, Action> run)
    {
        run("persistent arbitrary slices preserve complete small-scope results and work", SlicedDifferential);
        run("slice expiry preserves context and does not report resource exhaustion", SliceExpiry);
        run("persistent search continues after five verified candidates", FiveDoesNotStop);
        run("finite execution profiles stop at cumulative quotas", CumulativeCeilings);
        run("review unlimited ignores cumulative work quotas but retains slices and memory protection", ReviewUnlimited);
        run("persistent cancellation cannot publish an exhaustive result", Cancellation);
        run("persistent context uses full board flow policy and rule semantics", FullContextKey);
        run("persistent minimum T-spin line count filters TSS TSD TST and disables impossible four-line scope", MinimumLineClearCount);
        run("persistent minimum T-spin line count changes context and removes lower-clear scheduler buckets", MinimumLineClearScheduling);
        run("persistent metrics retain bounded history and coalesce unchanged display", MetricsAndPublication);
        run("persistent unknown pieces remain unknown", UnknownFlow);
        run("persistent immediate held-T proof survives unknown CURRENT", UnknownCurrentHeldT);
        run("execution profiles separate slice from cumulative allowance", ProfileLimits);
    }

    private static GoalDirectedSearchRequest Small(int maximum = 2) => new(
        SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows("####.#####", "####.#####", "####.#####")),
        new PieceFlowInput(CellKind.L, [CellKind.I, CellKind.O, CellKind.S, CellKind.Z], HoldKnowledge.KnownPiece, CellKind.T),
        MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus,
        new TSpinSearchOptions(MaxTotalPieces: maximum),
        structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 50_000));

    private static PersistentSearchOptions LargeOptions() =>
        PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewDeep) with
        {
            CumulativeCpuLimit = TimeSpan.FromMinutes(5), CumulativeStateLimit = 2_000_000,
            ConstructionPolicy = ConstructionPolicy.StrictRelevant,
            CumulativeOrderedLimit = 100_000, MaxEstimatedResidentBytes = 256L * 1024 * 1024,
        };

    private static void SlicedDifferential()
    {
        for (var maximum = 1; maximum <= 2; maximum++)
        {
            using var full = new PersistentTSpinSearchSession(Small(maximum), LargeOptions());
            var expected = Exhaust(full, new SearchSliceBudget(TimeSpan.FromSeconds(30), long.MaxValue, int.MaxValue, long.MaxValue));
            using var sliced = new PersistentTSpinSearchSession(Small(maximum), LargeOptions());
            var actual = Exhaust(sliced, new SearchSliceBudget(TimeSpan.FromMilliseconds(20), 17, 3, 2));
            Require(actual.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope, "Small scope was not complete.");
            Require(expected.Result.AllFirstMoves.Select(move => (move.Key, move.Rank, move.TotalPathCount))
                .SequenceEqual(actual.Result.AllFirstMoves.Select(move => (move.Key, move.Rank, move.TotalPathCount))),
                "Slicing changed exact first moves / ranking / multiplicity.");
            Require(expected.Metrics.StructuralStates == actual.Metrics.StructuralStates,
                "Slicing restarted already explored structural states.");
            Require(expected.Metrics.OrderedVerifications == actual.Metrics.OrderedVerifications,
                "Slicing repeated or dropped ordered constructions.");
        }
    }

    private static PersistentSearchSnapshot Exhaust(PersistentTSpinSearchSession session, SearchSliceBudget budget)
    {
        PersistentSearchSnapshot? snapshot = null;
        for (var i = 0; session.CanContinue && i < 10_000; i++) snapshot = session.Advance(budget);
        Require(snapshot is not null && !session.CanContinue, "The bounded small fixture did not terminate.");
        return snapshot!;
    }

    private static void SliceExpiry()
    {
        using var session = new PersistentTSpinSearchSession(Small(7), LargeOptions());
        var snapshot = session.Advance(new SearchSliceBudget(TimeSpan.FromTicks(1), 1, 1, 1));
        Require(snapshot.CanContinue && snapshot.Result.CoverageStatus != SearchCoverageStatus.ResourceLimited,
            "A quantum was confused with the session lifetime.");
        var later = session.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 1, 1, 1));
        Require(later.Metrics.SliceCount == 2 && later.Metrics.StructuralStates > 0,
            "The next quantum did not resume the same session.");
        Require(!later.Result.IsBestCertified && !later.Result.IsTopFiveCertified, "Discovery claimed a proof.");
    }

    private static void FiveDoesNotStop()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z..."));
        var request = new GoalDirectedSearchRequest(board,
            new PieceFlowInput(CellKind.T, [CellKind.O, CellKind.L, CellKind.S, CellKind.I, CellKind.T, CellKind.Z, CellKind.J]),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 7));
        using var session = new PersistentTSpinSearchSession(request, LargeOptions());
        var first = session.Advance(new SearchSliceBudget(TimeSpan.FromTicks(1), 1, 1, 1));
        Require(first.Result.TopCandidates.Count > 0, "Immediate verified fixture has no candidate.");
        // The retention pool's already-verified independent first moves simulate any earlier generator's discoveries.
        foreach (var firstMove in Enumerable.Range(0, 5))
            session.CandidatePool.Add(Phase7Tests.CreateRankedPath(3, firstMove, 0,
                TetrioParity.Search.Ranking.TerrainQuality.Balanced));
        Require(session.CandidatePool.TopCandidates.Count == 5, "Fixture did not retain five first moves.");
        var next = session.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 1, 1, 1));
        Require(next.CanContinue && next.Metrics.StructuralStates > first.Metrics.StructuralStates,
            "Five candidate representatives stopped candidate discovery.");
    }

    private static void CumulativeCeilings()
    {
        foreach (var profile in Enum.GetValues<SearchExecutionProfile>()
                     .Where(profile => profile != SearchExecutionProfile.ReviewUnlimited))
        {
            using var stateLimited = new PersistentTSpinSearchSession(Small(7),
                PersistentSearchOptions.ForProfile(profile) with
                {
                    CumulativeCpuLimit = TimeSpan.FromMinutes(5),
                    CumulativeStateLimit = 1,
                    CumulativeOrderedLimit = 100_000,
                });
            var state = stateLimited.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 128, 8, 8));
            Require(!state.CanContinue && state.Result.CoverageStatus == SearchCoverageStatus.ResourceLimited &&
                state.Metrics.StructuralStates == 1, $"{profile} cumulative state ceiling was not respected.");
        }
        using var memoryLimited = new PersistentTSpinSearchSession(Small(7), LargeOptions() with
            { MaxEstimatedResidentBytes = 1024, ReachabilityCacheBytes = 0 });
        var memory = memoryLimited.Advance(new SearchSliceBudget(TimeSpan.FromSeconds(1), 128, 8, 8));
        Require(!memory.CanContinue && memory.Result.Completeness == SearchCompleteness.MemoryLimitReached,
            "Memory pressure silently completed or discarded proof work.");
    }

    private static void ReviewUnlimited()
    {
        var options = PersistentSearchOptions.ForProfile(SearchExecutionProfile.ReviewUnlimited) with
        {
            // These deliberately tiny values must not become hidden sentinels for this policy.
            CumulativeCpuLimit = TimeSpan.FromTicks(1),
            CumulativeStateLimit = 1,
            CumulativeOrderedLimit = 1,
        };
        Require(options.HasUnlimitedCumulativeWork &&
            options.CumulativeLimitPolicy == CumulativeSearchLimitPolicy.UnlimitedCpuStateAndOrdered,
            "ReviewUnlimited did not declare its no-cumulative-work policy.");

        using var session = new PersistentTSpinSearchSession(Small(2), options);
        var slice = new SearchSliceBudget(TimeSpan.FromMilliseconds(10), 2, 1, 1);
        PersistentSearchSnapshot? snapshot = null;
        for (var i = 0; session.CanContinue && i < 10_000; i++) snapshot = session.Advance(slice);
        Require(snapshot is not null && !snapshot.CanContinue &&
            snapshot.Result.CoverageStatus == SearchCoverageStatus.CompleteInScope,
            "ReviewUnlimited did not finish the known exact scope naturally.");
        Require(snapshot!.Metrics.StructuralStates > options.CumulativeStateLimit &&
            snapshot.Metrics.OrderedVerifications > options.CumulativeOrderedLimit &&
            snapshot.Metrics.ActiveElapsed > options.CumulativeCpuLimit,
            "ReviewUnlimited stopped at a configured cumulative CPU/state/ordered quota.");

        using var memoryLimited = new PersistentTSpinSearchSession(Small(7), options with
        {
            MaxEstimatedResidentBytes = 1024,
            ReachabilityCacheBytes = 0,
        });
        var memory = memoryLimited.Advance(slice);
        Require(!memory.CanContinue && memory.Result.Completeness == SearchCompleteness.MemoryLimitReached,
            "ReviewUnlimited bypassed retained-memory protection.");

        using var cancelledSession = new PersistentTSpinSearchSession(Small(7), options);
        using var stop = new CancellationTokenSource();
        stop.Cancel();
        var cancelled = cancelledSession.Advance(slice, stop.Token);
        Require(!cancelled.CanContinue && cancelled.Result.CoverageStatus == SearchCoverageStatus.Cancelled,
            "ReviewUnlimited bypassed context cancellation.");
    }

    private static void Cancellation()
    {
        using var session = new PersistentTSpinSearchSession(Small(7), LargeOptions());
        using var stop = new CancellationTokenSource();
        stop.Cancel();
        var cancelled = session.Advance(SearchSliceBudget.Unlimited, stop.Token);
        Require(!cancelled.CanContinue && cancelled.Result.CoverageStatus == SearchCoverageStatus.Cancelled &&
            !cancelled.Result.IsBestCertified, "Cancelled work claimed exact coverage.");
    }

    private static void FullContextKey()
    {
        var request = Small();
        var original = SearchSessionKey.Create(request);
        Require(original == SearchSessionKey.Create(Small()), "Equal immutable context missed.");
        Require(original != original with { Board = original.Board.WithCell(0, 39) }, "Hidden occupancy was ignored.");
        Require(original != original with { NextIndex = 1 }, "NEXT position was ignored.");
        Require(original != original with { HoldAvailable = false }, "HOLD availability was ignored.");
        Require(original != original with { HeldPiece = CellKind.I }, "Held piece was ignored.");
        Require(original != original with { HoldKnowledge = HoldKnowledge.Unknown }, "HOLD knowledge was ignored.");
        Require(original != original with { KnownNextPrefix = original.KnownNextPrefix + 'T' }, "Known NEXT suffix was ignored.");
        Require(original != original with { ConstructionPolicy = ConstructionPolicy.ExactOneParking }, "Policy was ignored.");
        Require(original != original with { Objective = SearchObjective.CertifiedBest }, "Objective was ignored.");
        var movement = new MovementRuleProfile(request.MovementRules.Id, request.MovementRules.KickProvider, false, true);
        Require(original.Rules != SearchRuleKey.Create(movement, request.SpinRules), "180 semantics were ignored.");
        var spin = new SpinRuleProfile(request.SpinRules.Id, request.SpinRules.RecognitionRule, MiniPolicy.AlwaysFull);
        Require(original.Rules != SearchRuleKey.Create(request.MovementRules, spin), "Spin semantics were ignored.");
    }

    private static void MinimumLineClearCount()
    {
        var cases = new[]
        {
            (Id: "current-t-immediate", Maximum: 1, Minimum: 0, ExpectedClear: 1),
            (Id: "one-parking", Maximum: 2, Minimum: 2, ExpectedClear: 2),
            (Id: "rare-tst", Maximum: 2, Minimum: 3, ExpectedClear: 3),
        };
        foreach (var item in cases)
        {
            var request = ScenarioRequest(item.Id, item.Maximum, item.Minimum);
            using var session = new PersistentTSpinSearchSession(request, LargeOptions());
            var snapshot = Exhaust(session,
                new SearchSliceBudget(TimeSpan.FromSeconds(30), long.MaxValue, int.MaxValue, long.MaxValue));
            Require(session.CandidatePool.Paths.Count > 0,
                $"Minimum={item.Minimum} lost the expected {item.ExpectedClear}-line fixture {item.Id}.");
            Require(session.CandidatePool.Paths.All(path => path.Rank.LineClearCount >= item.Minimum),
                $"Minimum={item.Minimum} published a below-threshold candidate for {item.Id}.");
            Require(session.CandidatePool.Paths.Any(path => path.Rank.LineClearCount == item.ExpectedClear),
                $"Minimum={item.Minimum} did not retain the expected clear class {item.ExpectedClear} for {item.Id}.");
            Require(snapshot.Result.TopCandidates.All(move => move.Rank.LineClearCount >= item.Minimum),
                $"Minimum={item.Minimum} exposed a below-threshold first move for {item.Id}.");
            Require(session.VerifiedPlans.Root.TerminalSuffixes.All(suffix =>
                    suffix.Path.Rank.LineClearCount >= item.Minimum),
                $"Minimum={item.Minimum} admitted a below-threshold path to the verified DAG for {item.Id}.");
        }

        var impossible = ScenarioRequest("rare-tst", maximum: 2, minimum: 4);
        using var disabled = new PersistentTSpinSearchSession(impossible, LargeOptions());
        var disabledSnapshot = Exhaust(disabled,
            new SearchSliceBudget(TimeSpan.FromSeconds(30), long.MaxValue, int.MaxValue, long.MaxValue));
        Require(disabled.CandidatePool.Count == 0 && disabled.VerifiedPlans.PathCount == 0 &&
                disabledSnapshot.Result.TopCandidates.Count == 0,
            "Minimum=4 published a T-spin even though T-spins clear at most three lines.");
    }

    private static void MinimumLineClearScheduling()
    {
        var baseline = ScenarioRequest("rare-tst", maximum: 3, minimum: 0);
        var filtered = ScenarioRequest("rare-tst", maximum: 3, minimum: 3);
        Require(SearchSessionKey.Create(baseline) != SearchSessionKey.Create(filtered),
            "Minimum line-clear scope was omitted from SearchSessionKey.");

        using var session = new PersistentTSpinSearchSession(filtered, LargeOptions());
        var snapshot = session.Advance(new SearchSliceBudget(TimeSpan.FromMilliseconds(100), 64, 8, 8));
        Require(snapshot.Metrics.Buckets.Count > 0,
            "Minimum=3 fixture did not initialize structural scheduler buckets.");
        Require(snapshot.Metrics.Buckets.All(bucket => bucket.Key.TargetClearCount >= 3),
            "Minimum=3 still scheduled TSS/TSD structural buckets.");
        Require(snapshot.Metrics.Generators.All(generator => generator.TargetClearCount >= 3),
            "Minimum=3 diagnostics reported generator work for TSS/TSD buckets.");
    }

    private static GoalDirectedSearchRequest ScenarioRequest(string id, int maximum, int minimum)
    {
        var scenario = AnytimeBenchmarkCorpus.Create().Single(item => item.Id == id);
        return new GoalDirectedSearchRequest(scenario.Board, scenario.Flow, AnytimeBenchmarkCorpus.Movement(scenario),
            SpinRuleProfile.TetrioAllMiniPlus,
            new TSpinSearchOptions(MaxTotalPieces: maximum, MinimumLineClearCount: minimum),
            structuralBudget: new SearchBudget(MaxVisitedStates: 2_000_000, MaxResults: 50_000));
    }

    private static void MetricsAndPublication()
    {
        using var session = new PersistentTSpinSearchSession(Small(7), LargeOptions());
        var first = session.Advance(new SearchSliceBudget(TimeSpan.FromTicks(1), 1, 1, 1));
        Require(first.PublicationChanged, "Initial snapshot was suppressed.");
        PersistentSearchSnapshot latest = first;
        for (var i = 0; i < 80; i++) latest = session.Advance(new SearchSliceBudget(TimeSpan.FromTicks(1), 1, 1, 1));
        Require(latest.Metrics.RecentSlices.Count <= 64 && latest.Metrics.SliceCount == 81,
            "Metric history grew without a bound or lost its cumulative counter.");
        Require(!latest.PublicationChanged, "Unchanged candidates / coverage triggered repeated UI updates.");
        Require(latest.Metrics.AllocatedBytes > 0 && latest.Metrics.PeakEstimatedResidentBytes > 0,
            "Measured allocation or resident estimate is absent.");
        if (OperatingSystem.IsWindows()) Require(latest.Metrics.Cpu is not null, "Windows per-thread CPU time was unavailable.");
    }

    private static void UnknownFlow()
    {
        var request = new GoalDirectedSearchRequest(SearchBoard.Empty, new PieceFlowInput(null, [], HoldKnowledge.Unknown),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus);
        using var session = new PersistentTSpinSearchSession(request);
        var result = session.Advance(SearchSliceBudget.Unlimited);
        Require(result.Result.CoverageStatus == SearchCoverageStatus.UnknownPieceFlow &&
            result.Result.TopCandidates.Count == 0 && !result.CanContinue, "Unknown pieces were invented.");
    }

    private static void ProfileLimits()
    {
        foreach (var profile in Enum.GetValues<SearchExecutionProfile>())
        {
            var options = PersistentSearchOptions.ForProfile(profile).Validate();
            if (profile == SearchExecutionProfile.ReviewUnlimited)
                Require(options.HasUnlimitedCumulativeWork, "ReviewUnlimited was given a finite cumulative policy.");
            else
                Require(!options.HasUnlimitedCumulativeWork &&
                    options.CumulativeCpuLimit > options.Slice.TimeQuantum &&
                    options.CumulativeStateLimit > options.Slice.StructuralStateQuantum,
                    "Finite session is a renamed single slice or lost its cumulative policy.");
            Require(options.YieldAfter(TimeSpan.FromMilliseconds(100)) > TimeSpan.Zero, "Worker has no duty-cycle yield.");
        }
    }

    private static void UnknownCurrentHeldT()
    {
        var board = SearchBoard.FromBoardSnapshot(BoardSnapshot.FromBottomRows(
            "OOLIIII.JJ", "OOLLLZ...J", ".....ZZ..J", "......Z..."));
        var request = new GoalDirectedSearchRequest(board,
            new PieceFlowInput(null, [], HoldKnowledge.KnownPiece, CellKind.T),
            MovementRuleProfile.TetrioSrsPlus, SpinRuleProfile.TetrioAllMiniPlus, new TSpinSearchOptions(MaxTotalPieces: 1));
        using var session = new PersistentTSpinSearchSession(request);
        var snapshot = session.Advance(SearchSliceBudget.Unlimited);
        Require(snapshot.Result.TopCandidates.Count > 0 && snapshot.Result.CoverageStatus == SearchCoverageStatus.UnknownPieceFlow &&
            session.VerifiedPlans.NodeCount == 1, "Immediate exact HOLD T was lost or unknown flow created a child state.");
    }

    private static void Require(bool value, string reason)
    {
        if (!value) throw new InvalidOperationException(reason);
    }
}
